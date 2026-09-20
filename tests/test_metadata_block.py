from __future__ import annotations

import gc
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pytest

from anydataset._io.locking import FileLockError
from anydataset.dataset.abc import MapStyleABC
from anydataset.dataset.metadata import Column, Field
from anydataset.store import _metadata as storage
from anydataset.store._metadata import MetadataBlock, MetadataBlockWriter
from anydataset.types.item import AudioView, Modality, Role, TextView


WAVE = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM, "num_samples")
TEXT = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")
CODES = (Role.DEFAULT, Modality.AUDIO, AudioView.DAC, "shape")


def _values(*values: int) -> Column:
    return Column(np.array(values, dtype=np.int64))


def _crash_writer(root: str, committed: bool) -> None:
    writer = MetadataBlockWriter.resume(root)
    writer.write({WAVE: _values(100, 101)})
    # Emulate written dirty pages reaching disk before publication.
    writer._allocation.mapping.flush()
    os.fsync(writer._allocation.file.fileno())
    if committed:
        writer.commit()
    os._exit(17)


def _child_read(root: str, connection) -> None:
    with MetadataBlock(root) as reader:
        connection.send((len(reader), reader[0][WAVE]))
        connection.recv()
        connection.send((len(reader), reader.refresh(), reader[-1][WAVE]))
    connection.close()


def test_growth_is_explicit_and_keeps_the_same_mapping(tmp_path: Path) -> None:
    root = tmp_path / "block"
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=8) as writer:
        allocation = (root / "metadata.bin").stat()
        with MetadataBlock(root) as reader:
            mapping = reader._allocation.mapping
            writer.write({WAVE: _values(4, 6)})
            assert writer.pending_count == 2
            assert len(reader) == reader.refresh() == 0
            with pytest.raises(IndexError, match="committed"):
                reader[0]
            assert writer.commit() == 2
            assert len(reader) == 0
            assert reader.refresh() == 2
            old = reader.read_many([1, 0, 1])
            writer.write({WAVE: _values(9)})
            writer.commit()
            assert len(reader) == 2
            assert old[WAVE].values.tolist() == [6, 4, 6]
            assert reader.refresh() == 3
            assert reader[-1][WAVE] == 9
            assert reader._allocation.mapping is mapping
            assert writer.seal() == 3
            reader.refresh()
            assert reader.sealed
            with pytest.raises(RuntimeError, match="sealed"):
                writer.write({WAVE: _values(2)})
        after = (root / "metadata.bin").stat()
        assert (allocation.st_ino, allocation.st_size) == (after.st_ino, after.st_size)
    with pytest.raises(ValueError, match="Sealed"):
        MetadataBlockWriter.resume(root)


def test_independent_blocks_have_separate_capacity_and_mapping(tmp_path: Path) -> None:
    first = tmp_path / "0"
    second = tmp_path / "1"
    with MetadataBlockWriter.claim(first, [Field(WAVE)], capacity=2) as writer:
        writer.write({WAVE: _values(2, 3)})
        writer.seal()
    with MetadataBlockWriter.claim(
        second, [Field(WAVE)], capacity=2, start=2
    ) as writer:
        writer.write({WAVE: _values(4)})
        writer.commit()
        with MetadataBlock(first) as left, MetadataBlock(second) as right:
            assert left.start == 0 and right.start == 2
            assert len(left) == 2 and len(right) == 1
            assert left._allocation.mapping is not right._allocation.mapping
            assert left[1][WAVE] == 3 and right[0][WAVE] == 4
            with pytest.raises(ValueError, match="capacity"):
                writer.write({WAVE: _values(5, 6)})


def test_typed_columns_validity_and_copy_lifetime(tmp_path: Path) -> None:
    fields = [
        Field(WAVE, nullable=True),
        Field(CODES, shape=(2,)),
        Field(TEXT, "float64"),
    ]
    with MetadataBlockWriter.claim(tmp_path / "b", fields, capacity=4) as writer:
        writer.write(
            {
                WAVE: Column(
                    np.array([0, 99], dtype=np.int64), np.array([True, False])
                ),
                CODES: Column(np.array([[8, 20], [8, 30]], dtype=np.int64)),
                TEXT: Column(np.array([1.5, 2.5], dtype=np.float64)),
            }
        )
        writer.commit()
        with MetadataBlock(tmp_path / "b") as reader:
            assert reader[0][WAVE] == 0
            assert reader[1][WAVE] is None
            np.testing.assert_array_equal(reader[1][CODES], [8, 30])
            columns = reader.read_many(np.array([1, 0, 1]), fields=[CODES, WAVE])
            assert list(columns) == [CODES, WAVE]
            np.testing.assert_array_equal(columns[WAVE].valid, [False, True, False])
            assert reader.read_many([], fields=[CODES])[CODES].values.shape == (0, 2)
            with pytest.raises(ValueError, match="read-only"):
                columns[CODES].values[0, 0] = 99
            columns[CODES].values.flags.writeable = True
            columns[CODES].values[0, 0] = 99
            assert reader[1][CODES][0] == 8
            with pytest.raises(KeyError):
                reader.read_many([0], fields=[(*TEXT[:3], "missing")])
            with pytest.raises(TypeError, match="booleans"):
                reader.read_many([True])
            with pytest.raises(TypeError, match="integer"):
                reader.read_many(np.array([0.0]))
            with pytest.raises(IndexError):
                reader.read_many(np.array([2**64 - 1], dtype=np.uint64))
        assert columns[CODES].values[0, 0] == 99  # Owned after reader.close().


def test_validity_append_does_not_rewrite_committed_bytes(tmp_path: Path) -> None:
    root = tmp_path / "b"
    with MetadataBlockWriter.claim(
        root, [Field(WAVE, nullable=True)], capacity=8
    ) as writer:
        writer.write({WAVE: Column(np.array([5], dtype=np.int64), np.array([False]))})
        writer.commit()
        layout = writer._allocation.layout[0]
        before = (root / "metadata.bin").read_bytes()
        writer.write({WAVE: _values(6, 7)})
        writer.commit()
        after = (root / "metadata.bin").read_bytes()
        assert (
            before[layout.offset : layout.offset + 8]
            == after[layout.offset : layout.offset + 8]
        )
        assert before[layout.valid_offset] == after[layout.valid_offset] == 0
        with MetadataBlock(root) as reader:
            assert reader[0][WAVE] is None
            assert reader[1][WAVE] == 6


def test_inheritance_pins_parent_prefix_and_composes_row_maps(tmp_path: Path) -> None:
    base, derived, selected = (
        tmp_path / name for name in ("base", "derived", "selected")
    )
    with MetadataBlockWriter.claim(
        base, [Field(WAVE), Field(TEXT)], capacity=4
    ) as writer:
        writer.write({WAVE: _values(10, 20, 30), TEXT: _values(1, 2, 3)})
        writer.commit()
        with MetadataBlock(base) as parent:
            with MetadataBlockWriter.claim(
                derived, [Field(CODES, shape=(2,))], capacity=4, parent=parent
            ) as child:
                writer.write({WAVE: _values(40), TEXT: _values(4)})
                writer.commit()
                parent.refresh()
                with pytest.raises(IndexError, match="committed"):
                    child.write(
                        {CODES: Column(np.array([[8, 40]]))}, parent_indexes=[3]
                    )
                child.write(
                    {CODES: Column(np.array([[8, 30], [8, 10], [8, 20]]))},
                    parent_indexes=[2, 0, 1],
                )
                child.seal()
            with MetadataBlock(derived) as derived_reader:
                with MetadataBlockWriter.claim(
                    selected, [], capacity=2, parent=derived_reader
                ) as projection:
                    projection.write({}, parent_indexes=[1, 0])
                    projection.seal()
    with MetadataBlock(selected) as reader:
        assert reader[0][WAVE] == 10
        assert reader[1][TEXT] == 3
        np.testing.assert_array_equal(reader[1][CODES], [8, 30])
        assert reader.read_many([1, 0, 1])[WAVE].values.tolist() == [30, 10, 30]
        assert len(reader._bindings[WAVE].maps) == 2
        with pytest.raises(ValueError, match="inherited"):
            MetadataBlockWriter.claim(
                tmp_path / "bad", [Field(WAVE)], capacity=2, parent=reader
            )


@pytest.mark.parametrize("committed", [False, True])
def test_hard_crash_resumes_from_durable_watermark(
    tmp_path: Path, committed: bool
) -> None:
    root = tmp_path / "b"
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=8) as writer:
        writer.write({WAVE: _values(7)})
        writer.commit()
    process = mp.get_context("spawn").Process(
        target=_crash_writer, args=(str(root), committed)
    )
    process.start()
    process.join(30)
    assert process.exitcode == 17
    with MetadataBlock(root) as reader:
        assert len(reader) == (3 if committed else 1)
        with MetadataBlockWriter.resume(root) as writer:
            assert writer.pending_count == 0
            writer.write({WAVE: _values(42)})
            writer.seal()
        reader.refresh()
        assert reader[0][WAVE] == 7
        assert reader[-1][WAVE] == 42
        assert len(reader) == (4 if committed else 2)


def test_live_reader_in_another_process(tmp_path: Path) -> None:
    root = tmp_path / "b"
    ctx = mp.get_context("spawn")
    left, right = ctx.Pipe()
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=4) as writer:
        writer.write({WAVE: _values(3)})
        writer.commit()
        process = ctx.Process(target=_child_read, args=(str(root), right))
        process.start()
        try:
            assert left.poll(30)
            assert left.recv() == (1, 3)
            writer.write({WAVE: _values(5)})
            writer.commit()
            left.send("refresh")
            assert left.poll(30)
            assert left.recv() == (1, 2, 5)
        finally:
            process.join(10)
            if process.is_alive():
                process.kill()
                process.join()
            left.close()
            right.close()
        assert process.exitcode == 0


@pytest.mark.parametrize("after_rename", [False, True])
def test_publication_failure_requires_reopen(
    tmp_path: Path, monkeypatch, after_rename: bool
) -> None:
    root = tmp_path / "b"
    write = storage.atomic_write_bytes
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=4) as writer:
        writer.write({WAVE: _values(1)})

        def fail(path, data):
            if after_rename:
                write(path, data)
            raise OSError("publication failure")

        with monkeypatch.context() as patch:
            patch.setattr(storage, "atomic_write_bytes", fail)
            with pytest.raises(OSError, match="publication"):
                writer.commit()
            with pytest.raises(RuntimeError, match="resume"):
                writer.write({WAVE: _values(2)})
        with MetadataBlock(root) as reader:
            assert len(reader) == int(after_rename)
    with MetadataBlockWriter.resume(root) as resumed:
        assert resumed.committed_count == int(after_rename)
        resumed.write({WAVE: _values(2)})
        resumed.seal()
    with MetadataBlock(root) as reader:
        assert reader[-1][WAVE] == 2


def test_single_writer_lease_and_rejected_writes_do_not_publish(tmp_path: Path) -> None:
    root = tmp_path / "b"
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=2) as writer:
        with pytest.raises(FileLockError):
            MetadataBlockWriter.resume(root)
        with pytest.raises(FileLockError):
            MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=2)
        with pytest.raises(ValueError, match="dtype"):
            writer.write({WAVE: Column(np.array([1.5]))})
        with pytest.raises(ValueError, match="exactly"):
            writer.write({TEXT: _values(1)})
        writer.write({WAVE: _values(9)})
        assert writer.committed_count == 0
    with MetadataBlockWriter.resume(root) as writer:
        assert writer.committed_count == writer.pending_count == 0
        writer.write({WAVE: _values(2)})
        writer.seal()
    with MetadataBlock(root) as reader:
        assert reader[0][WAVE] == 2


def test_borrow_cannot_be_unmapped_while_arrays_survive(tmp_path: Path) -> None:
    root = tmp_path / "b"
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=4) as writer:
        writer.write({WAVE: _values(3, 4)})
        writer.commit()
    reader = MetadataBlock(root)
    with reader.borrow(0, 2) as columns:
        values = columns[WAVE].values
        assert not values.flags.writeable
        with pytest.raises(ValueError):
            values.flags.writeable = True
        with pytest.raises(RuntimeError, match="borrowed"):
            reader.close()
    with pytest.raises(RuntimeError, match="escaped"):
        reader.close()
    assert values.tolist() == [3, 4]
    del values, columns
    gc.collect()
    reader.close()
    with pytest.raises(RuntimeError, match="closed"):
        reader[0]


def test_schema_version_and_watermark_corruption_are_explicit(tmp_path: Path) -> None:
    root = tmp_path / "b"
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=2) as writer:
        writer.write({WAVE: _values(1)})
        writer.commit()
    with MetadataBlock(root) as reader:
        state = json.loads((root / "commit.json").read_text())
        state["count"] = 0
        (root / "commit.json").write_text(json.dumps(state))
        with pytest.raises(ValueError, match="append-only"):
            reader.refresh()
    descriptor = json.loads((root / "block.json").read_text())
    descriptor["version"] = 999
    (root / "block.json").write_text(json.dumps(descriptor))
    with pytest.raises(ValueError, match="migration"):
        MetadataBlock(root)


def test_reads_need_only_metadata_files(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "b"
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=2) as writer:
        writer.write({WAVE: _values(3, 4)})
        writer.seal()
    with MetadataBlock(root) as reader:
        # After opening, point and batch reads require neither filesystem
        # discovery nor opening any parent Sample/payload path.
        def forbidden(*args, **kwargs):
            raise AssertionError("Unexpected filesystem access")

        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", forbidden)
            patch.setattr(Path, "stat", forbidden)
            assert reader[1][WAVE] == 4
            assert reader.read_many([1, 0])[WAVE].values.tolist() == [4, 3]


def test_dataset_metadata_is_an_explicit_capability(tmp_path: Path) -> None:
    class PayloadOnly(MapStyleABC):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            raise AssertionError("Metadata must not decode a sample")

    with pytest.raises(NotImplementedError, match="prepare it explicitly"):
        PayloadOnly().metadata

    root = tmp_path / "b"
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=2) as writer:
        writer.write({WAVE: _values(2, 3)})
        writer.seal()
    with MetadataBlock(root) as reader:

        class Dataset(PayloadOnly):
            @property
            def metadata(self):
                return reader

        assert Dataset().metadata[1][WAVE] == 3


def test_parent_allocation_replacement_is_rejected(tmp_path: Path) -> None:
    parent_root, root = tmp_path / "parent", tmp_path / "derived"
    with MetadataBlockWriter.claim(parent_root, [Field(WAVE)], capacity=2) as writer:
        writer.write({WAVE: _values(5)})
        writer.commit()
    with MetadataBlock(parent_root) as parent:
        with MetadataBlockWriter.claim(root, [], capacity=2, parent=parent) as writer:
            writer.write({}, parent_indexes=[0])
            writer.seal()
    parent_root.rename(tmp_path / "retained")
    with MetadataBlockWriter.claim(parent_root, [Field(WAVE)], capacity=2) as writer:
        writer.write({WAVE: _values(999)})
        writer.seal()
    with pytest.raises(ValueError, match="snapshot is unavailable"):
        MetadataBlock(root)


def test_replaced_mapping_rejected_at_refresh(tmp_path: Path) -> None:
    root = tmp_path / "b"
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=2) as writer:
        writer.write({WAVE: _values(3)})
        writer.commit()
    with MetadataBlock(root) as reader:
        path = root / "metadata.bin"
        replacement = root / "replacement.bin"
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        with pytest.raises(ValueError, match="replaced or resized"):
            reader.refresh()


def test_bad_parent_row_does_not_leak_mapping_on_open(tmp_path: Path) -> None:
    parent_root, root = tmp_path / "parent", tmp_path / "derived"
    with MetadataBlockWriter.claim(parent_root, [Field(WAVE)], capacity=2) as writer:
        writer.write({WAVE: _values(5)})
        writer.seal()
    with MetadataBlock(parent_root) as parent:
        with MetadataBlockWriter.claim(root, [], capacity=2, parent=parent) as writer:
            writer.write({}, parent_indexes=[0])
            writer.seal()
    # Corrupt an external row map, while retaining the schema header.
    with (root / "metadata.bin").open("r+b") as file:
        file.seek(64)
        file.write(np.array([99], dtype="<i8").tobytes())
    with pytest.raises(ValueError, match="pinned parent prefix"):
        MetadataBlock(root)


def test_readonly_reader_needs_no_write_access(tmp_path: Path) -> None:
    root = tmp_path / "b"
    with MetadataBlockWriter.claim(root, [Field(WAVE)], capacity=2) as writer:
        writer.write({WAVE: _values(5)})
        writer.seal()
    for path in root.iterdir():
        path.chmod(0o444)
    root.chmod(0o555)
    try:
        with MetadataBlock(root) as reader:
            assert reader[0][WAVE] == 5
    finally:
        root.chmod(0o755)
        for path in root.iterdir():
            path.chmod(0o644)


def test_failed_projection_does_not_pin_an_unreturned_array(tmp_path: Path) -> None:
    root = tmp_path / "b"
    with MetadataBlockWriter.claim(
        root, [Field(WAVE, nullable=True)], capacity=2
    ) as writer:
        writer.write({WAVE: _values(3)})
        writer.seal()
    reader = MetadataBlock(root)
    # Keep the exception traceback alive while closing. It must not retain
    # a mapped array for the valid field preceding the missing field.
    with pytest.raises(KeyError) as failure:
        reader.read_many([0], fields=[WAVE, TEXT])
    with pytest.raises(KeyError) as borrowed_failure:
        with reader.borrow(0, 1, fields=[WAVE, TEXT]):
            pytest.fail("Invalid projection should have failed before yielding")
    reader.close()
    assert failure.value.args == (TEXT,)
    assert borrowed_failure.value.args == (TEXT,)
