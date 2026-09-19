from __future__ import annotations

import json
import os
import shutil
import stat
from pathlib import Path

import pytest

from anydataset.store.materialize import segments as segment_module
from anydataset.store.materialize import pack as pack_module
from anydataset.store.part import commit as commit_module
from anydataset._io.atomic import replace_dir
from anydataset._io.locking import FileLock, FileLockError
from anydataset._io.permissions import touch
from anydataset._runtime.resume import index_batch_id
from anydataset.store.jsonio import read_json, write_json
from anydataset.store.materialize.materializer import ViewMaterializer
from anydataset.store.materialize.pack import (
    pack_materialization_segments,
    pack_materializer_fragments,
)
from anydataset.store.materialize.segments import (
    SegmentCatalog,
    SegmentEntry,
    SegmentPublisher,
    PACKED_PREFIX_VALIDATION_FILENAME,
    write_catalog,
    producer_lock_path,
)
from anydataset.store.part.commit import (
    commit_store_fragments,
    compact_completed_fragment_indexes,
)
from anydataset.store.part.writer import DatasetFragmentWriter, write_sample_records
from anydataset.store.reader import read_store_dataset
from anydataset.permissions import WritePermissions
from anydataset.types import Modality, Role, TextItem, TextReq, TextView


_TEXT_SCHEMA = {
    (Role.DEFAULT, Modality.TEXT): TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset(),
    )
}


def _sample(value: str):
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: value},
        )
    }


def _write_store(path: Path, sample_id: str, value: str) -> None:
    def write(root: Path) -> Path:
        count, views = write_sample_records(
            root,
            [(0, sample_id, _sample(value))],
            dataset_id="pack-test",
            split="train",
            views=None,
            max_shard_samples=100_000,
            max_shard_bytes=None,
            provenance={},
        )
        assert count == 1
        del views
        touch(root / ".ready")
        return root

    replace_dir(path, write)


def _append_catalog_segment(root: Path, index: int, *, sealed: bool = False) -> None:
    raw = read_json(root / "catalog.json")
    assert isinstance(raw, dict)
    entries = [
        SegmentEntry(
            entry["revision"],
            entry["start"],
            entry["sample_count"],
            entry["store_path"],
        )
        for entry in raw["entries"]
    ]
    revision = len(entries)
    relative = f"segments/{revision:08d}-{index:012d}-{index + 1:012d}"

    def write(segment_root: Path) -> Path:
        write_sample_records(
            segment_root,
            [(0, f"sample-{index}", _sample(f"value-{index}"))],
            dataset_id="pack-test",
            split="train",
            views=None,
            max_shard_samples=100_000,
            max_shard_bytes=None,
            provenance={},
            shard_prefix="fragment-",
        )
        touch(segment_root / ".ready")
        return segment_root

    replace_dir(root / relative, write)
    entries.append(SegmentEntry(revision, index, 1, relative))
    write_catalog(
        root,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=sealed),
    )


def test_pack_materialization_segments_merges_consecutive_segments(tmp_path: Path):
    source = tmp_path / "source"
    segments = source / "segments"
    segments.mkdir(parents=True)
    entries = []
    for index in range(4):
        temporary = tmp_path / f"segment-{index}"
        _write_store(temporary, f"sample-{index}", f"value-{index}")
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        temporary.rename(source / relative)
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=True),
    )

    packed = pack_materialization_segments(source, tmp_path / "packed", group_size=2)
    with read_store_dataset(
        packed / "segments/00000000-000000000000-000000000002"
    ) as first:
        assert len(first) == 2
        assert first.sample_ids([0, 1]) == ("sample-0", "sample-1")
    with read_store_dataset(
        packed / "segments/00000001-000000000002-000000000004"
    ) as second:
        assert second.sample_ids([0, 1]) == ("sample-2", "sample-3")

    catalog = json.loads((packed / "catalog.json").read_text())
    assert len(catalog["entries"]) == 2
    assert catalog["sealed"] is True
    assert source.is_dir()


def test_segment_pack_repack_moves_raw_payloads_without_decoding_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(2):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=True),
    )
    source_inodes = {path.stat().st_ino for path in source.rglob("*.tar")}

    from anydataset.store.reader import StoreDataset

    with monkeypatch.context() as scoped:
        scoped.setattr(
            StoreDataset,
            "__getitem__",
            lambda *_args: (_ for _ in ()).throw(AssertionError("decoded sample")),
        )
        packed = pack_materialization_segments(
            source,
            tmp_path / "packed",
            group_size=2,
        )

    packed_tars = list(packed.rglob("*.tar"))
    assert len(packed_tars) == 1
    assert packed_tars[0].stat().st_ino not in source_inodes
    with read_store_dataset(
        packed / read_json(packed / "catalog.json")["entries"][0]["store_path"]
    ) as dataset:
        assert dataset.sample_ids([0, 1]) == ("sample-0", "sample-1")
        assert (
            dataset[1][(Role.DEFAULT, Modality.TEXT)].views[TextView.TEXT] == "value-1"
        )


def test_segment_pack_reuse_hardlinks_payload_shards(tmp_path: Path):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(2):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=True),
    )
    source_inodes = {path.stat().st_ino for path in source.rglob("*.tar")}

    packed = pack_materialization_segments(
        source,
        tmp_path / "packed",
        group_size=2,
        payload_mode="reuse",
    )

    packed_tars = list(packed.rglob("*.tar"))
    assert len(packed_tars) == 2
    assert {path.stat().st_ino for path in packed_tars} == source_inodes
    entry = read_json(packed / "catalog.json")["entries"][0]
    with read_store_dataset(packed / entry["store_path"]) as dataset:
        assert dataset.sample_ids([0, 1]) == ("sample-0", "sample-1")


@pytest.mark.parametrize("payload_mode", ["reuse", "repack"])
def test_segment_pack_slice_merge_bounds_fan_in_without_shard_collisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload_mode: str,
):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(5):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=True),
    )
    monkeypatch.setattr(commit_module, "_MERGE_FAN_IN", 2)

    packed = pack_materialization_segments(
        source,
        tmp_path / "packed",
        group_size=5,
        payload_mode=payload_mode,
    )

    catalog = read_json(packed / "catalog.json")
    assert len(list(packed.rglob("*.tar"))) == (5 if payload_mode == "reuse" else 1)
    with read_store_dataset(packed / catalog["entries"][0]["store_path"]) as dataset:
        assert dataset.sample_ids(range(5)) == tuple(
            f"sample-{index}" for index in range(5)
        )
        assert [
            dataset[index][Role.DEFAULT, Modality.TEXT].text() for index in range(5)
        ] == [f"value-{index}" for index in range(5)]


def test_segment_pack_reuses_stable_prefix_and_extends_open_tail(tmp_path: Path):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(3):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=False),
    )
    packed = pack_materialization_segments(source, tmp_path / "packed", group_size=2)
    first_catalog = read_json(packed / "catalog.json")
    first_path = packed / first_catalog["entries"][0]["store_path"] / "dataset.json"
    first_inode = first_path.stat().st_ino
    assert read_json(packed / "pack-state.json")["open_tail"] is True

    _append_catalog_segment(packed, 3)
    repacked = pack_materialization_segments(
        packed,
        tmp_path / "repacked",
        group_size=2,
    )

    catalog = read_json(repacked / "catalog.json")
    assert [entry["sample_count"] for entry in catalog["entries"]] == [2, 2]
    assert (
        repacked / catalog["entries"][0]["store_path"] / "dataset.json"
    ).stat().st_ino == first_inode
    state = read_json(repacked / "pack-state.json")
    assert state["open_tail"] is False
    assert [entry["source_entries"] for entry in state["entries"]] == [2, 2]


def test_segment_pack_accepts_legacy_packed_catalog_without_state(tmp_path: Path):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(2):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=False),
    )
    packed = pack_materialization_segments(source, tmp_path / "packed", group_size=2)
    (packed / "pack-state.json").unlink()
    _append_catalog_segment(packed, 2)

    repacked = pack_materialization_segments(
        packed, tmp_path / "repacked", group_size=2
    )

    assert (repacked / "pack-state.json").is_file()
    catalog = read_json(repacked / "catalog.json")
    assert sum(entry["sample_count"] for entry in catalog["entries"]) == 3


def test_segment_pack_extends_explicit_legacy_base_without_repacking_raw_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    base_source = tmp_path / "base-source"
    (base_source / "segments").mkdir(parents=True)
    base_entries = []
    for index in range(4):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(base_source / relative, f"sample-{index}", f"value-{index}")
        base_entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        base_source,
        SegmentCatalog("pack-test", "train", {}, tuple(base_entries), sealed=True),
    )
    base = pack_materialization_segments(
        base_source,
        tmp_path / "base",
        group_size=2,
    )
    (base / "pack-state.json").unlink()
    base_catalog = read_json(base / "catalog.json")
    base_manifest = base / base_catalog["entries"][0]["store_path"] / "dataset.json"
    base_inode = base_manifest.stat().st_ino

    source = tmp_path / "source-with-suffix"
    (source / "segments").mkdir(parents=True)
    source_entries = []
    for index in range(6):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        source_entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(source_entries), sealed=False),
    )

    from anydataset.store.reader import StoreDataset

    with monkeypatch.context() as scoped:
        scoped.setattr(
            StoreDataset,
            "__getitem__",
            lambda *_args: (_ for _ in ()).throw(AssertionError("decoded sample")),
        )
        extended = pack_materialization_segments(
            source,
            tmp_path / "extended",
            base=base,
            group_size=2,
        )

    catalog = read_json(extended / "catalog.json")
    assert [entry["sample_count"] for entry in catalog["entries"]] == [2, 2, 2]
    assert (
        extended / catalog["entries"][0]["store_path"] / "dataset.json"
    ).stat().st_ino == base_inode
    assert read_json(extended / "pack-state.json")["entries"][-1]["start"] == 4


def test_segment_pack_extends_legacy_packed_prefix_in_place(
    tmp_path: Path,
):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(4):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=False),
    )
    packed = pack_materialization_segments(source, tmp_path / "packed", group_size=2)
    (packed / "pack-state.json").unlink()
    old_catalog = read_json(packed / "catalog.json")
    old_manifest = packed / old_catalog["entries"][0]["store_path"] / "dataset.json"
    old_inode = old_manifest.stat().st_ino
    _append_catalog_segment(packed, 4)

    extended = pack_materialization_segments(
        packed,
        tmp_path / "extended",
        group_size=2,
    )
    catalog = read_json(extended / "catalog.json")
    assert [entry["sample_count"] for entry in catalog["entries"]] == [2, 2, 1]
    assert (
        extended / catalog["entries"][0]["store_path"] / "dataset.json"
    ).stat().st_ino == old_inode


def test_segment_pack_extends_legacy_large_prefix_without_scanning_old_groups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """A legacy packed prefix is copied while only the appended suffix is read."""

    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(12):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=False),
    )

    # Simulate the historical layout: several immutable groups, but no
    # incremental sidecar.  Appended producer segments use a namespaced shard
    # prefix and therefore delimit the reusable legacy prefix.
    packed = pack_materialization_segments(source, tmp_path / "packed", group_size=3)
    old_catalog = read_json(packed / "catalog.json")
    old_paths = tuple(entry["store_path"] for entry in old_catalog["entries"])
    old_inodes = tuple(
        (packed / path / "dataset.json").stat().st_ino for path in old_paths
    )
    (packed / "pack-state.json").unlink()
    for index in range(12, 15):
        _append_catalog_segment(packed, index)

    validated_starts: list[int] = []
    original_validate = pack_module._validate_segment_entries

    def track_validation(
        root: Path,
        catalog: SegmentCatalog,
        suffix: tuple[SegmentEntry, ...],
    ) -> None:
        validated_starts.extend(entry.start for entry in suffix)
        original_validate(root, catalog, suffix)

    monkeypatch.setattr(pack_module, "_validate_segment_entries", track_validation)
    extended = pack_materialization_segments(
        packed,
        tmp_path / "extended",
        group_size=3,
    )

    assert validated_starts == [12, 13, 14]
    catalog = read_json(extended / "catalog.json")
    assert [entry["sample_count"] for entry in catalog["entries"]] == [3] * 5
    assert (
        tuple((extended / path / "dataset.json").stat().st_ino for path in old_paths)
        == old_inodes
    )


def test_segment_pack_target_sample_count_bounds_groups(tmp_path: Path):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(3):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=True),
    )

    packed = pack_materialization_segments(
        source,
        tmp_path / "packed",
        group_size=8,
        target_segment_samples=1,
    )

    catalog = read_json(packed / "catalog.json")
    assert [entry["sample_count"] for entry in catalog["entries"]] == [1, 1, 1]


def test_segment_pack_policy_change_rewrites_previous_groups(tmp_path: Path):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(2):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(source / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=True),
    )
    packed = pack_materialization_segments(source, tmp_path / "packed", group_size=2)
    old_catalog = read_json(packed / "catalog.json")
    old_manifest = packed / old_catalog["entries"][0]["store_path"] / "dataset.json"

    repacked = pack_materialization_segments(
        packed,
        tmp_path / "repacked",
        group_size=1,
    )

    catalog = read_json(repacked / "catalog.json")
    assert len(catalog["entries"]) == 1
    new_manifest = repacked / catalog["entries"][0]["store_path"] / "dataset.json"
    assert new_manifest.stat().st_ino != old_manifest.stat().st_ino


def test_segment_pack_rejects_malformed_pack_state(tmp_path: Path):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    relative = "segments/00000000-000000000000-000000000001"
    _write_store(source / relative, "sample-0", "value-0")
    write_catalog(
        source,
        SegmentCatalog(
            "pack-test", "train", {}, (SegmentEntry(0, 0, 1, relative),), True
        ),
    )
    packed = pack_materialization_segments(source, tmp_path / "packed")
    write_json(packed / "pack-state.json", {"schema_version": 999})

    with pytest.raises(ValueError, match="pack state schema version"):
        pack_materialization_segments(packed, tmp_path / "repacked")


def test_pack_materialization_segments_cleanup_source_after_publish(
    tmp_path: Path,
):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    temporary = tmp_path / "segment"
    _write_store(temporary, "sample-0", "value-0")
    relative = "segments/00000000-000000000000-000000000001"
    temporary.rename(source / relative)
    write_catalog(
        source,
        SegmentCatalog(
            "pack-test", "train", {}, (SegmentEntry(0, 0, 1, relative),), sealed=True
        ),
    )

    packed = pack_materialization_segments(
        source,
        tmp_path / "packed",
        cleanup_source=True,
    )

    assert packed.is_dir()
    assert not source.exists()


def test_pack_materialization_cleanup_failure_keeps_both_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    temporary = tmp_path / "segment"
    _write_store(temporary, "sample-0", "value-0")
    relative = "segments/00000000-000000000000-000000000001"
    temporary.rename(source / relative)
    write_catalog(
        source,
        SegmentCatalog(
            "pack-test", "train", {}, (SegmentEntry(0, 0, 1, relative),), sealed=True
        ),
    )

    def fail_cleanup(_path: Path) -> None:
        raise OSError("cleanup failed")

    monkeypatch.setattr(pack_module, "cleanup_dir", fail_cleanup)
    output = tmp_path / "packed"
    with pytest.raises(RuntimeError, match="output was published"):
        pack_materialization_segments(source, output, cleanup_source=True)

    assert output.is_dir()
    assert source.is_dir()


def test_pack_materialization_generation_failure_keeps_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    temporary = tmp_path / "segment"
    _write_store(temporary, "sample-0", "value-0")
    relative = "segments/00000000-000000000000-000000000001"
    temporary.rename(source / relative)
    write_catalog(
        source,
        SegmentCatalog(
            "pack-test", "train", {}, (SegmentEntry(0, 0, 1, relative),), sealed=True
        ),
    )

    def fail_pack(*_args: object, **_kwargs: object) -> Path:
        raise ValueError("generation failed")

    monkeypatch.setattr(pack_module, "_pack_segments_to", fail_pack)
    with pytest.raises(ValueError, match="generation failed"):
        pack_materialization_segments(source, tmp_path / "packed", cleanup_source=True)

    assert source.is_dir()
    assert not (tmp_path / "packed").exists()


def test_pack_materialization_segments_keeps_unsealed_catalog(tmp_path: Path):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    temporary = tmp_path / "segment"
    _write_store(temporary, "sample-0", "value-0")
    relative = "segments/00000000-000000000000-000000000001"
    temporary.rename(source / relative)
    write_catalog(
        source,
        SegmentCatalog(
            "pack-test",
            "train",
            {},
            (SegmentEntry(0, 0, 1, relative),),
            sealed=False,
        ),
    )

    packed = pack_materialization_segments(source, tmp_path / "packed")
    catalog = json.loads((packed / "catalog.json").read_text())
    assert catalog["sealed"] is False


def test_pack_materialization_segments_requires_free_producer_lock(tmp_path: Path):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    temporary = tmp_path / "segment"
    _write_store(temporary, "sample-0", "value-0")
    relative = "segments/00000000-000000000000-000000000001"
    temporary.rename(source / relative)
    write_catalog(
        source,
        SegmentCatalog(
            "pack-test",
            "train",
            {},
            (SegmentEntry(0, 0, 1, relative),),
            sealed=False,
        ),
    )

    with FileLock(producer_lock_path(source)):
        with pytest.raises(FileLockError, match="already held"):
            pack_materialization_segments(source, tmp_path / "packed")


def test_segment_pack_releases_producer_lock_during_payload_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    relative = "segments/00000000-000000000000-000000000001"
    _write_store(source / relative, "sample-0", "value-0")
    write_catalog(
        source,
        SegmentCatalog(
            "pack-test", "train", {}, (SegmentEntry(0, 0, 1, relative),), True
        ),
    )
    original = pack_module._pack_segments_to

    def assert_producer_is_free(*args: object, **kwargs: object) -> Path:
        with FileLock(producer_lock_path(source)):
            return original(*args, **kwargs)

    monkeypatch.setattr(pack_module, "_pack_segments_to", assert_producer_is_free)

    packed = pack_materialization_segments(source, tmp_path / "packed")

    assert packed.is_dir()


def test_packed_unsealed_catalog_can_resume_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(2):
        temporary = tmp_path / f"segment-{index}"
        _write_store(temporary, f"sample-{index}", f"value-{index}")
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        temporary.rename(source / relative)
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=False),
    )
    packed = pack_materialization_segments(
        source,
        tmp_path / "packed",
        group_size=2,
    )
    marker = packed / PACKED_PREFIX_VALIDATION_FILENAME
    assert marker.is_file()
    length_checks = 0
    sample_manifest_row_count = segment_module.sample_manifest_row_count

    def count_length_check(path: str | Path) -> int:
        nonlocal length_checks
        length_checks += 1
        return sample_manifest_row_count(path)

    monkeypatch.setattr(
        segment_module,
        "sample_manifest_row_count",
        count_length_check,
    )

    fragments = tmp_path / "fragments"
    fragment_id = index_batch_id((2,))
    DatasetFragmentWriter(
        fragments / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write([(2, "sample-2", _sample("value-2"))])
    publisher = SegmentPublisher(
        packed,
        fragments,
        dataset_id="pack-test",
        split="train",
        provenance={},
        schema=_TEXT_SCHEMA,
        max_shard_samples=100_000,
        max_shard_bytes=None,
        completed=(2,),
    )
    assert not marker.exists()
    assert length_checks == 1
    try:
        publisher.publish()
        assert publisher.sample_count == 3
        assert publisher.catalog.sealed is False
    finally:
        publisher.close()

    catalog = json.loads((packed / "catalog.json").read_text())
    assert [entry["sample_count"] for entry in catalog["entries"]] == [2, 1]
    repeated = SegmentPublisher(
        packed,
        fragments,
        dataset_id="pack-test",
        split="train",
        provenance={},
        schema=_TEXT_SCHEMA,
        max_shard_samples=100_000,
        max_shard_bytes=None,
        completed=(),
    )
    repeated.close()
    assert length_checks == 1


def test_publisher_resume_validates_packed_segment_length(tmp_path: Path):
    source = tmp_path / "source"
    (source / "segments").mkdir(parents=True)
    entries = []
    for index in range(2):
        temporary = tmp_path / f"segment-{index}"
        _write_store(temporary, f"sample-{index}", f"value-{index}")
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        temporary.rename(source / relative)
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(
        source,
        SegmentCatalog("pack-test", "train", {}, tuple(entries), sealed=False),
    )
    packed = pack_materialization_segments(
        source,
        tmp_path / "packed",
        group_size=2,
    )
    catalog = json.loads((packed / "catalog.json").read_text())
    catalog["entries"][0]["sample_count"] = 3
    write_json(packed / "catalog.json", catalog)
    segment_manifest_path = (
        packed / catalog["entries"][0]["store_path"] / "dataset.json"
    )
    segment_manifest = dict(read_json(segment_manifest_path))
    segment_manifest["sample_count"] = 3
    write_json(segment_manifest_path, segment_manifest)
    marker = packed / PACKED_PREFIX_VALIDATION_FILENAME

    with pytest.raises(ValueError, match="sample manifest row count"):
        SegmentPublisher(
            packed,
            tmp_path / "fragments",
            dataset_id="pack-test",
            split="train",
            provenance={},
            schema=_TEXT_SCHEMA,
            max_shard_samples=100_000,
            max_shard_bytes=None,
            completed=(),
        )
    assert marker.is_file()

    catalog["entries"][0]["sample_count"] = 2
    write_json(packed / "catalog.json", catalog)
    segment_manifest["sample_count"] = 2
    write_json(segment_manifest_path, segment_manifest)
    publisher = SegmentPublisher(
        packed,
        tmp_path / "fragments",
        dataset_id="pack-test",
        split="train",
        provenance={},
        schema=_TEXT_SCHEMA,
        max_shard_samples=100_000,
        max_shard_bytes=None,
        completed=(),
    )
    publisher.close()
    assert not marker.exists()


def test_pack_materializer_fragments_merges_indexes_and_keeps_resume(tmp_path: Path):
    source = tmp_path / "fragments"
    source.mkdir()
    for fragment_index in range(4):
        path = source / f"fragment-{fragment_index}"
        indexes = (fragment_index * 2, fragment_index * 2 + 1)

        def write(root: Path, indexes=indexes, fragment_index=fragment_index) -> Path:
            records = [
                (index, f"sample-{index}", _sample(f"value-{index}"))
                for index in indexes
            ]
            write_sample_records(
                root,
                records,
                dataset_id="pack-test",
                split="train",
                views=None,
                max_shard_samples=100_000,
                max_shard_bytes=None,
                provenance={},
            )
            write_json(
                root / "fragment.json",
                {
                    "dataset_id": "pack-test",
                    "split": "train",
                    "fragment_id": f"fragment-{fragment_index}",
                    "sample_count": len(indexes),
                    "sample_indexes": list(indexes),
                },
            )
            touch(root / ".ready")
            return root

        replace_dir(path, write)
    (source / "resume.json").write_text('{"input": "v1"}\n')

    packed = pack_materializer_fragments(source, tmp_path / "packed", group_size=2)
    fragments = sorted(path for path in packed.iterdir() if path.is_dir())
    assert len(fragments) == 2
    assert (packed / "resume.json").is_file()
    completed = compact_completed_fragment_indexes(
        packed,
        dataset_id="pack-test",
        split="train",
        expected=8,
    )
    assert tuple(completed) == tuple(range(8))
    assert source.is_dir()


def test_variable_fragment_pack_reuse_hardlinks_payload_shards(tmp_path: Path):
    source = tmp_path / "fragments"
    for index in range(2):
        fragment_id = index_batch_id((index,))
        DatasetFragmentWriter(
            source / fragment_id,
            dataset_id="pack-test",
            split="train",
            fragment_id=fragment_id,
            provenance={},
        ).write([(index, f"sample-{index}", _sample(f"value-{index}"))])
    source_inodes = {path.stat().st_ino for path in source.rglob("*.tar")}

    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        group_size=2,
        payload_mode="reuse",
    )

    packed_tars = list(packed.rglob("*.tar"))
    assert len(packed_tars) == 2
    assert {path.stat().st_ino for path in packed_tars} == source_inodes
    completed = compact_completed_fragment_indexes(
        packed,
        dataset_id="pack-test",
        split="train",
        expected=2,
    )
    assert tuple(completed) == (0, 1)


def test_fragment_commit_reuse_namespaces_shards_from_multiple_fragments(
    tmp_path: Path,
):
    source = tmp_path / "fragments"
    for index in range(2):
        fragment_id = index_batch_id((index,))
        DatasetFragmentWriter(
            source / fragment_id,
            dataset_id="pack-test",
            split="train",
            fragment_id=fragment_id,
            provenance={},
        ).write([(index, f"sample-{index}", _sample(f"value-{index}"))])
    source_inodes = {path.stat().st_ino for path in source.rglob("*.tar")}

    committed = tmp_path / "committed"
    commit_store_fragments(
        committed,
        source,
        dataset_id="pack-test",
        split="train",
        expected_sample_count=2,
        copy_payloads=False,
        repack_payloads=False,
    )

    target_tars = list(committed.rglob("*.tar"))
    assert len(target_tars) == 2
    assert {path.stat().st_ino for path in target_tars} == source_inodes
    with read_store_dataset(committed) as dataset:
        assert dataset.sample_ids([0, 1]) == ("sample-0", "sample-1")


def test_pack_materializer_fragments_bounds_group_size_before_source_scan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    def fail_logging(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("diagnostic sink failed")

    monkeypatch.setattr(pack_module, "write_warning", fail_logging)
    with pytest.raises(ValueError, match="group_size"):
        pack_module._pack_fragments_to(
            tmp_path / "packed",
            tmp_path / "source",
            (),
            group_size=pack_module._MAX_PACK_GROUP_SIZE + 1,
            max_shard_samples=None,
            max_shard_bytes=None,
            cache_permissions=None,
        )


def test_pack_materializer_fragments_bounds_explicit_source_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pack_module, "_MAX_PACK_FRAGMENT_PATHS", 1)
    with pytest.raises(ValueError, match="variable pack source paths"):
        pack_module._pack_fragments_to(
            tmp_path / "packed",
            tmp_path / "source",
            (tmp_path / "fragment-0", tmp_path / "fragment-1"),
            group_size=1,
            max_shard_samples=None,
            max_shard_bytes=None,
            cache_permissions=None,
        )


def test_fixed_pack_bounds_chunk_source_fan_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pack_module, "_MAX_PACK_FIXED_CHUNK_PATHS", 1)
    inventory = pack_module._FixedSourceInventory(tmp_path)
    try:
        inventory.add(0, tmp_path / "fragment-0", (0,))
        inventory.add(1, tmp_path / "fragment-1", (1,))
        inventory.finish()
        with pytest.raises(ValueError, match="fixed output chunk source fan-in"):
            inventory.paths_for_range(0, 2)
    finally:
        inventory.close()


def test_pack_materializer_fragments_cleanup_source_after_publish(
    tmp_path: Path,
):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id((0,))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write([(0, "sample-0", _sample("value-0"))])

    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        cleanup_source=True,
    )

    assert packed.is_dir()
    assert not source.exists()


def test_pack_materializer_fragments_allows_interleaved_sparse_indexes(
    tmp_path: Path,
):
    source = tmp_path / "fragments"
    for indexes in ((0, 3), (1, 2)):
        fragment_id = index_batch_id(indexes)
        DatasetFragmentWriter(
            source / fragment_id,
            dataset_id="pack-test",
            split="train",
            fragment_id=fragment_id,
            provenance={},
        ).write(
            [(index, f"sample-{index}", _sample(f"value-{index}")) for index in indexes]
        )
    (source / "resume.json").write_text('{"input": "v1"}\n')

    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        group_size=2,
    )
    completed = compact_completed_fragment_indexes(
        packed,
        dataset_id="pack-test",
        split="train",
        expected=4,
        validate_lengths=True,
    )
    assert tuple(completed) == (0, 1, 2, 3)


def test_pack_materializer_fragments_applies_output_permissions(tmp_path: Path):
    source = tmp_path / "fragments"
    source.mkdir()
    fragment = source / "fragment-0"

    def write(root: Path) -> Path:
        write_sample_records(
            root,
            [(0, "sample-0", _sample("value-0"))],
            dataset_id="pack-test",
            split="train",
            views=None,
            max_shard_samples=100_000,
            max_shard_bytes=None,
            provenance={},
        )
        write_json(
            root / "fragment.json",
            {
                "dataset_id": "pack-test",
                "split": "train",
                "fragment_id": "fragment-0",
                "sample_count": 1,
                "sample_indexes": [0],
            },
        )
        touch(root / ".ready")
        return root

    replace_dir(fragment, write)
    resume = source / "resume.json"
    resume.write_text('{"input": "v1"}\n')
    os.chmod(resume, 0o666)

    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        permissions=WritePermissions(file=0o600, directory=0o700),
    )
    assert stat.S_IMODE((packed / "resume.json").stat().st_mode) == 0o600


def test_pack_materializer_fragments_default_mode_follows_umask(tmp_path: Path):
    source = tmp_path / "fragments"
    indexes = (0,)
    fragment_id = index_batch_id(indexes)
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write([(0, "sample-0", _sample("value-0"))])
    resume = source / "resume.json"
    resume.write_text('{"input": "v1"}\n')
    os.chmod(resume, 0o666)

    previous_umask = os.umask(0o077)
    try:
        packed = pack_materializer_fragments(source, tmp_path / "packed")
    finally:
        os.umask(previous_umask)
    assert stat.S_IMODE((packed / "resume.json").stat().st_mode) == 0o600


def test_pack_materializer_fragments_fixed_layout_and_incremental_tail(
    tmp_path: Path,
):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id(tuple(range(5)))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(5)]
    )

    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        layout="fixed",
        fragment_samples=2,
    )
    layout = read_json(packed / "layout.json")
    assert layout["sample_count"] == 5
    assert layout["tail_count"] == 1
    assert layout["tail_fragment"] == "fixed-000000000004-000000000005"
    assert layout["fixed_fragments"] == [
        "fixed-000000000000-000000000002",
        "fixed-000000000002-000000000004",
        "fixed-000000000004-000000000005",
    ]
    first_inode = (
        (packed / layout["fixed_fragments"][0] / "fragment.json").stat().st_ino
    )

    delta = packed / "delta"
    DatasetFragmentWriter(
        delta,
        dataset_id="pack-test",
        split="train",
        fragment_id="delta",
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(5, 8)]
    )
    repacked = pack_materializer_fragments(
        packed,
        tmp_path / "repacked",
        layout="fixed",
        fragment_samples=2,
    )
    repacked_layout = read_json(repacked / "layout.json")
    assert repacked_layout["sample_count"] == 8
    assert repacked_layout["fixed_fragments"] == [
        "fixed-000000000000-000000000002",
        "fixed-000000000002-000000000004",
        "fixed-000000000004-000000000006",
        "fixed-000000000006-000000000008",
    ]
    assert (
        repacked / repacked_layout["fixed_fragments"][0] / "fragment.json"
    ).stat().st_ino == first_inode
    completed = compact_completed_fragment_indexes(
        repacked,
        dataset_id="pack-test",
        split="train",
        expected=8,
    )
    assert tuple(completed) == tuple(range(8))

    committed = tmp_path / "committed"
    commit_store_fragments(
        committed,
        repacked,
        dataset_id="pack-test",
        split="train",
        expected_sample_count=8,
        provenance={},
    )
    with read_store_dataset(committed) as dataset:
        assert dataset.sample_ids(range(8)) == tuple(
            f"sample-{index}" for index in range(8)
        )


def test_pack_materializer_fragments_fixed_repartition_warns(tmp_path: Path):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id(tuple(range(5)))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(5)]
    )
    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        layout="fixed",
        fragment_samples=2,
    )
    with pytest.warns(RuntimeWarning, match="Repartitioning packed materialization"):
        repartitioned = pack_materializer_fragments(
            packed,
            tmp_path / "repartitioned",
            layout="fixed",
            fragment_samples=3,
        )
    layout = read_json(repartitioned / "layout.json")
    assert layout["fragment_samples"] == 3
    assert layout["fixed_fragments"] == [
        "fixed-000000000000-000000000003",
        "fixed-000000000003-000000000005",
    ]


def test_fixed_pack_accepts_legacy_layout_without_shard_policy(tmp_path: Path):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id(tuple(range(2)))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(2)]
    )
    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        layout="fixed",
        fragment_samples=2,
    )
    layout = read_json(packed / "layout.json")
    layout.pop("pack_policy")
    write_json(packed / "layout.json", layout)
    source_manifest = packed / layout["fixed_fragments"][0] / "dataset.json"

    repacked = pack_materializer_fragments(
        packed,
        tmp_path / "repacked",
        layout="fixed",
        fragment_samples=2,
    )

    new_layout = read_json(repacked / "layout.json")
    assert new_layout["pack_policy"]["max_shard_samples"] == 100_000
    target_manifest = repacked / new_layout["fixed_fragments"][0] / "dataset.json"
    assert target_manifest.stat().st_ino == source_manifest.stat().st_ino


def test_fixed_pack_shard_policy_change_repartitions_prefix(tmp_path: Path):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id(tuple(range(2)))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(2)]
    )
    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        layout="fixed",
        fragment_samples=2,
    )
    layout = read_json(packed / "layout.json")
    source_manifest = packed / layout["fixed_fragments"][0] / "dataset.json"

    with pytest.warns(RuntimeWarning, match="different payload shard policy"):
        repacked = pack_materializer_fragments(
            packed,
            tmp_path / "repacked",
            layout="fixed",
            fragment_samples=2,
            max_shard_samples=1,
        )

    new_layout = read_json(repacked / "layout.json")
    assert new_layout["pack_policy"]["max_shard_samples"] == 1
    target_manifest = repacked / new_layout["fixed_fragments"][0] / "dataset.json"
    assert target_manifest.stat().st_ino != source_manifest.stat().st_ino


def test_fixed_pack_reuses_recorded_shard_policy_when_override_is_omitted(
    tmp_path: Path,
):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id(tuple(range(2)))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(2)]
    )
    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        layout="fixed",
        fragment_samples=1,
        max_shard_samples=1,
    )
    layout = read_json(packed / "layout.json")
    source_manifest = packed / layout["fixed_fragments"][0] / "dataset.json"

    repacked = pack_materializer_fragments(
        packed,
        tmp_path / "repacked",
        layout="fixed",
        fragment_samples=1,
    )

    new_layout = read_json(repacked / "layout.json")
    assert new_layout["pack_policy"]["max_shard_samples"] == 1
    target_manifest = repacked / new_layout["fixed_fragments"][0] / "dataset.json"
    assert target_manifest.stat().st_ino == source_manifest.stat().st_ino


def test_fixed_repack_explicit_permissions_copies_prefix_files(
    tmp_path: Path,
):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id(tuple(range(2)))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(2)]
    )
    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        layout="fixed",
        fragment_samples=2,
    )
    source_file = packed / "fixed-000000000000-000000000002" / "fragment.json"

    permissions = WritePermissions(file=0o600, directory=0o700)
    repacked = pack_materializer_fragments(
        packed,
        tmp_path / "repacked",
        layout="fixed",
        fragment_samples=2,
        permissions=permissions,
    )
    target_file = repacked / "fixed-000000000000-000000000002" / "fragment.json"
    assert target_file.stat().st_ino != source_file.stat().st_ino
    assert stat.S_IMODE(target_file.stat().st_mode) == permissions.file


def test_fixed_layout_resume_rejects_delta_overlap(tmp_path: Path):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id(tuple(range(3)))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(3)]
    )
    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        layout="fixed",
        fragment_samples=2,
    )
    DatasetFragmentWriter(
        packed / "overlap",
        dataset_id="pack-test",
        split="train",
        fragment_id="overlap",
        provenance={},
    ).write([(1, "sample-1", _sample("value-1"))])
    with pytest.raises(ValueError, match="overlaps the fixed prefix"):
        compact_completed_fragment_indexes(
            packed,
            dataset_id="pack-test",
            split="train",
            expected=3,
        )


def test_fixed_layout_rejects_unlisted_fixed_delta(tmp_path: Path):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id(tuple(range(2)))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(2)]
    )
    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        layout="fixed",
        fragment_samples=2,
    )

    # A fixed fragment with an arbitrary directory name must not be mistaken
    # for a variable delta when it carries the fixed coordinate marker.
    delta = packed / "custom-fixed-tail"
    DatasetFragmentWriter(
        delta,
        dataset_id="pack-test",
        split="train",
        fragment_id="custom-fixed-tail",
        provenance={},
    ).write([(2, "sample-2", _sample("value-2"))])
    metadata = dict(read_json(delta / "fragment.json"))
    metadata["sample_start"] = 2
    write_json(delta / "fragment.json", metadata)

    with pytest.raises(ValueError, match="not listed by layout"):
        pack_materializer_fragments(
            packed,
            tmp_path / "repacked",
            layout="fixed",
            fragment_samples=2,
        )


def test_fixed_layout_rejects_missing_fragment_directory(tmp_path: Path):
    source = tmp_path / "fragments"
    fragment_id = index_batch_id(tuple(range(2)))
    DatasetFragmentWriter(
        source / fragment_id,
        dataset_id="pack-test",
        split="train",
        fragment_id=fragment_id,
        provenance={},
    ).write(
        [(index, f"sample-{index}", _sample(f"value-{index}")) for index in range(2)]
    )
    packed = pack_materializer_fragments(
        source,
        tmp_path / "packed",
        layout="fixed",
        fragment_samples=2,
    )
    shutil.rmtree(packed / "fixed-000000000000-000000000002")

    with pytest.raises(ValueError, match="listed by layout is missing"):
        compact_completed_fragment_indexes(
            packed,
            dataset_id="pack-test",
            split="train",
            expected=2,
        )


def test_resume_length_validation_rejects_inconsistent_packed_fragment(
    tmp_path: Path,
):
    source = tmp_path / "fragments"
    source.mkdir()
    fragment = source / "fragment-0"

    def write(root: Path) -> Path:
        write_sample_records(
            root,
            [(0, "sample-0", _sample("value-0"))],
            dataset_id="pack-test",
            split="train",
            views=None,
            max_shard_samples=100_000,
            max_shard_bytes=None,
            provenance={},
        )
        write_json(
            root / "fragment.json",
            {
                "dataset_id": "pack-test",
                "split": "train",
                "fragment_id": "fragment-0",
                "sample_count": 2,
                "sample_indexes": [0, 1],
            },
        )
        touch(root / ".ready")
        return root

    replace_dir(fragment, write)
    manifest_path = fragment / "dataset.json"
    manifest = dict(read_json(manifest_path))
    manifest["sample_count"] = 2
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="sample manifest row count"):
        compact_completed_fragment_indexes(
            source,
            dataset_id="pack-test",
            split="train",
            expected=2,
            validate_lengths=True,
        )


def test_small_fragment_samples_warn():
    with pytest.warns(RuntimeWarning, match="below 1000"):
        ViewMaterializer("unused", fragment_samples=999)


def _resume_source(root: Path, count: int = 6) -> Path:
    (root / "segments").mkdir(parents=True)
    entries = []
    for index in range(count):
        relative = f"segments/{index:08d}-{index:012d}-{index + 1:012d}"
        _write_store(root / relative, f"sample-{index}", f"value-{index}")
        entries.append(SegmentEntry(index, index, 1, relative))
    write_catalog(root, SegmentCatalog("pack-test", "train", {}, tuple(entries)))
    return root


def _interrupted_pack(source: Path, output: Path, monkeypatch, **kwargs) -> Path:
    commit = pack_module.commit_store_slices
    calls = 0

    def interrupt(*args, **options):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InterruptedError("simulated interruption")
        return commit(*args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(pack_module, "commit_store_slices", interrupt)
        with pytest.raises(InterruptedError, match="simulated interruption"):
            pack_materialization_segments(source, output, group_size=2, **kwargs)
    assert not output.exists()
    return next(output.parent.glob(f".{output.name}.pack-*.tmp"))


@pytest.mark.parametrize("payload_mode", ["reuse", "repack"])
def test_segment_pack_resumes_checkpointed_groups(tmp_path, monkeypatch, payload_mode):
    source = _resume_source(tmp_path / "source")
    output = tmp_path / "packed"
    stage = _interrupted_pack(source, output, monkeypatch, payload_mode=payload_mode)
    first = next((stage / "segments").iterdir())
    inode = (first / "samples.parquet").stat().st_ino
    commit = pack_module.commit_store_slices
    written = []

    def track(target, *args, **kwargs):
        written.append(target.name)
        return commit(target, *args, **kwargs)

    monkeypatch.setattr(pack_module, "commit_store_slices", track)
    pack_materialization_segments(
        source, output, group_size=2, payload_mode=payload_mode
    )
    assert len(written) == 2
    assert first.name not in written
    assert (output / "segments" / first.name / "samples.parquet").stat().st_ino == inode
    assert not stage.exists()
    assert len(list((output / ".pack-progress").glob("*.json"))) == 3
    catalog = read_json(output / "catalog.json")
    assert [entry["start"] for entry in catalog["entries"]] == [0, 2, 4]
    ids = []
    values = []
    for entry in catalog["entries"]:
        with read_store_dataset(output / entry["store_path"]) as dataset:
            ids.extend(dataset.sample_ids(list(range(len(dataset)))))
            values.extend(
                dataset[index][Role.DEFAULT, Modality.TEXT].text()
                for index in range(len(dataset))
            )
    assert ids == [f"sample-{index}" for index in range(6)]
    assert values == [f"value-{index}" for index in range(6)]


def test_segment_pack_redoes_uncheckpointed_group_and_orphan(tmp_path, monkeypatch):
    source = _resume_source(tmp_path / "source")
    output = tmp_path / "packed"
    write = pack_module.write_json

    def fail_checkpoint(path, *args, **kwargs):
        if path.parent.name == ".pack-progress" and path.name == "00000001.json":
            raise InterruptedError("checkpoint not written")
        return write(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pack_module, "write_json", fail_checkpoint)
        with pytest.raises(InterruptedError):
            pack_materialization_segments(source, output, group_size=2)
    stage = next(tmp_path.glob(".packed.pack-*.tmp"))
    entries = sorted((stage / "segments").iterdir())
    assert len(entries) == 2
    orphan = stage / "segments" / f".{entries[1].name}.interrupted.tmp"
    orphan.mkdir()
    (orphan / "partial.parquet").write_bytes(b"incomplete")
    commit = pack_module.commit_store_slices
    written = []

    def track(target, *args, **kwargs):
        written.append(target.name)
        return commit(target, *args, **kwargs)

    monkeypatch.setattr(pack_module, "commit_store_slices", track)
    pack_materialization_segments(source, output, group_size=2)
    assert written[0] == entries[1].name
    assert len(written) == 2
    assert not list((output / "segments").glob(".*.tmp"))


@pytest.mark.parametrize("phase", ["catalog", "publish"])
def test_segment_pack_resumes_after_all_groups_complete(tmp_path, monkeypatch, phase):
    source = _resume_source(tmp_path / "source")
    output = tmp_path / "packed"
    replace = pack_module.os.replace

    def fail_replace(src, dst):
        if Path(dst) == output:
            raise InterruptedError("publish interrupted")
        return replace(src, dst)

    def fail_catalog(*args, **kwargs):
        raise InterruptedError("catalog interrupted")

    with monkeypatch.context() as patch:
        if phase == "catalog":
            patch.setattr(pack_module, "write_catalog", fail_catalog)
        else:
            patch.setattr(pack_module.os, "replace", fail_replace)
        with pytest.raises(InterruptedError):
            pack_materialization_segments(source, output, group_size=2)
    assert not output.exists()

    def no_repack(*args, **kwargs):
        raise AssertionError("completed groups must not be rewritten")

    monkeypatch.setattr(pack_module, "commit_store_slices", no_repack)
    pack_materialization_segments(source, output, group_size=2)
    assert len(read_json(output / "catalog.json")["entries"]) == 3
    assert len(read_json(output / "pack-state.json")["entries"]) == 3


@pytest.mark.parametrize("change", ["policy", "source", "permissions"])
def test_segment_pack_changed_request_selects_new_staging(
    tmp_path, monkeypatch, change
):
    source = _resume_source(tmp_path / "source")
    output = tmp_path / "packed"
    stage = _interrupted_pack(source, output, monkeypatch)
    first = next((stage / "segments").iterdir())
    inode = (first / "samples.parquet").stat().st_ino
    kwargs = {"group_size": 2}
    if change == "policy":
        kwargs["group_size"] = 3
    elif change == "source":
        _append_catalog_segment(source, 6)
    else:
        kwargs["permissions"] = WritePermissions(file=0o640, directory=0o750)
    pack_materialization_segments(source, output, **kwargs)
    assert stage.is_dir()
    assert (first / "samples.parquet").stat().st_ino == inode
    new_entry = read_json(output / "catalog.json")["entries"][0]
    assert (output / new_entry["store_path"] / "samples.parquet").stat().st_ino != inode
    assert read_json(output / "pack-staging.json") != read_json(
        stage / "pack-staging.json"
    )


@pytest.mark.parametrize("damage", ["header", "checkpoint", "missing", "modified"])
def test_segment_pack_rejects_invalid_checkpoint(tmp_path, monkeypatch, damage):
    source = _resume_source(tmp_path / "source")
    output = tmp_path / "packed"
    stage = _interrupted_pack(source, output, monkeypatch)
    if damage == "header":
        header = read_json(stage / "pack-staging.json")
        header["schema_version"] = 99
        write_json(stage / "pack-staging.json", header)
    elif damage == "checkpoint":
        write_json(stage / ".pack-progress/00000000.json", {"schema_version": 99})
    else:
        first = next((stage / "segments").iterdir()) / "samples.parquet"
        if damage == "missing":
            first.unlink()
        else:
            first.write_bytes(b"truncated")
    with pytest.raises(
        ValueError, match="identity mismatch|Invalid segment pack|files changed"
    ):
        pack_materialization_segments(source, output, group_size=2)
    assert not output.exists()
    assert stage.is_dir()


def test_segment_pack_serializes_different_sources_to_same_output(
    tmp_path, monkeypatch
):
    source = _resume_source(tmp_path / "source")
    other = _resume_source(tmp_path / "other")
    output = tmp_path / "packed"
    commit = pack_module.commit_store_slices

    def competing(*args, **kwargs):
        with pytest.raises(FileLockError, match="already held"):
            pack_materialization_segments(other, output, group_size=3)
        return commit(*args, **kwargs)

    monkeypatch.setattr(pack_module, "commit_store_slices", competing)
    pack_materialization_segments(source, output, group_size=2)
    assert len(list(tmp_path.glob(".packed.pack-*.tmp"))) == 0


def test_segment_pack_resumes_after_hard_process_exit(tmp_path, monkeypatch):
    import subprocess
    import sys

    source = _resume_source(tmp_path / "source")
    output = tmp_path / "packed"
    script = """
import os, sys
from anydataset.store.materialize import pack
commit = pack.commit_store_slices
calls = 0
def interrupted(*args, **kwargs):
    global calls
    calls += 1
    if calls == 2:
        os._exit(73)
    return commit(*args, **kwargs)
pack.commit_store_slices = interrupted
pack.pack_materialization_segments(sys.argv[1], sys.argv[2], group_size=2)
"""
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", script, str(source), str(output)],
        env={**os.environ, "PYTHONPATH": str(Path(pack_module.__file__).parents[3])},
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 73, result.stderr.decode()
    stage = next(tmp_path.glob(".packed.pack-*.tmp"))
    first = next((stage / "segments").iterdir())
    inode = (first / "samples.parquet").stat().st_ino
    pack_materialization_segments(source, output, group_size=2)
    assert (output / "segments" / first.name / "samples.parquet").stat().st_ino == inode
    assert not stage.exists()


def test_segment_pack_resumes_copied_base_prefix(tmp_path, monkeypatch):
    source = _resume_source(tmp_path / "source", count=3)
    base = pack_materialization_segments(source, tmp_path / "base", group_size=2)
    for index in range(3, 6):
        _append_catalog_segment(source, index)
    output = tmp_path / "packed"
    stage = _interrupted_pack(source, output, monkeypatch, base=base)
    first = sorted((stage / "segments").iterdir())[0]
    inode = (first / "samples.parquet").stat().st_ino
    copy_tree = pack_module._copy_tree

    def no_prefix_copy(src, dst):
        if src.parent == base / "segments":
            raise AssertionError("checkpointed prefix must not be copied again")
        return copy_tree(src, dst)

    monkeypatch.setattr(pack_module, "_copy_tree", no_prefix_copy)
    pack_materialization_segments(source, output, base=base, group_size=2)
    assert (output / "segments" / first.name / "samples.parquet").stat().st_ino == inode
    assert [
        e["sample_count"] for e in read_json(output / "catalog.json")["entries"]
    ] == [2, 2, 2]


def test_segment_pack_does_not_adopt_legacy_random_staging(tmp_path):
    source = _resume_source(tmp_path / "source", count=2)
    orphan = tmp_path / ".packed.deadbeef.tmp"
    orphan.mkdir()
    (orphan / "old.parquet").write_bytes(b"unknown origin")
    pack_materialization_segments(source, tmp_path / "packed", group_size=2)
    assert (orphan / "old.parquet").read_bytes() == b"unknown origin"
    assert not (tmp_path / "packed/old.parquet").exists()


def test_segment_pack_recovers_interrupted_initial_header(tmp_path, monkeypatch):
    source = _resume_source(tmp_path / "source", count=2)
    output = tmp_path / "packed"
    write = pack_module.write_json

    def interrupted_header(path, *args, **kwargs):
        if path.name == "pack-staging.json":
            (path.parent / ".pack-staging.json.deadbeef.tmp").write_bytes(b"partial")
            raise InterruptedError("header interrupted")
        return write(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pack_module, "write_json", interrupted_header)
        with pytest.raises(InterruptedError):
            pack_materialization_segments(source, output, group_size=2)
    stage = next(tmp_path.glob(".packed.pack-*.tmp"))
    pack_materialization_segments(source, output, group_size=2)
    assert not stage.exists()
    assert not list(output.glob(".pack-staging.json.*.tmp"))


def test_segment_pack_resumes_with_explicit_permissions(tmp_path, monkeypatch):
    source = _resume_source(tmp_path / "source")
    output = tmp_path / "new-parent" / "packed"
    permissions = WritePermissions(file=0o640, directory=0o750)
    previous_umask = os.umask(0)
    try:
        stage = _interrupted_pack(source, output, monkeypatch, permissions=permissions)
        pack_materialization_segments(
            source, output, group_size=2, permissions=permissions
        )
    finally:
        os.umask(previous_umask)
    assert not stage.exists()
    assert stat.S_IMODE(output.parent.stat().st_mode) == permissions.directory
    assert (
        stat.S_IMODE((output.parent / ".packed.pack.lock").stat().st_mode)
        == permissions.file
    )
    assert (
        stat.S_IMODE((output / ".pack-progress/00000000.json").stat().st_mode)
        == permissions.file
    )


def test_segment_pack_redoes_partial_base_copy(tmp_path, monkeypatch):
    source = _resume_source(tmp_path / "source", count=4)
    base = pack_materialization_segments(source, tmp_path / "base", group_size=2)
    _append_catalog_segment(source, 4)
    output = tmp_path / "packed"
    copy_tree = pack_module._copy_tree
    calls = 0

    def interrupt(src, dst):
        nonlocal calls
        if src.parent == base / "segments":
            calls += 1
            if calls == 2:
                dst.mkdir(parents=True)
                (dst / "partial").write_bytes(b"interrupted")
                raise InterruptedError("base copy interrupted")
        return copy_tree(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(pack_module, "_copy_tree", interrupt)
        with pytest.raises(InterruptedError, match="base copy"):
            pack_materialization_segments(source, output, base=base, group_size=2)
    stage = next(tmp_path.glob(".packed.pack-*.tmp"))
    assert len(list((stage / ".pack-progress").glob("*.json"))) == 1
    pack_materialization_segments(source, output, base=base, group_size=2)
    assert not list(output.rglob("partial"))
    assert [
        e["sample_count"] for e in read_json(output / "catalog.json")["entries"]
    ] == [2, 2, 1]


def test_segment_pack_128_repack_matches_single_pass(tmp_path, monkeypatch):
    from anydataset.store.manifest.io import read_view_manifest

    source = _resume_source(tmp_path / "source", count=256)
    packed = pack_materialization_segments(source, tmp_path / "packed", group_size=128)
    monkeypatch.setattr(commit_module, "_MERGE_FAN_IN", 256)
    single_pass = pack_materialization_segments(
        source, tmp_path / "single-pass", group_size=128
    )
    catalog = read_json(packed / "catalog.json")
    assert [entry["sample_count"] for entry in catalog["entries"]] == [128, 128]
    view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
    for entry in catalog["entries"]:
        start = entry["start"]
        group = packed / entry["store_path"]
        reference = single_pass / entry["store_path"]
        manifest = tuple(read_view_manifest(group, view))
        assert [row.key for row in manifest] == [
            f"{index:012d}.txt" for index in range(128)
        ]
        assert manifest == tuple(read_view_manifest(reference, view))
        with read_store_dataset(group) as dataset:
            assert dataset.sample_ids(range(128)) == tuple(
                f"sample-{index}" for index in range(start, start + 128)
            )
            assert [
                dataset[index][Role.DEFAULT, Modality.TEXT].text()
                for index in range(128)
            ] == [f"value-{index}" for index in range(start, start + 128)]
