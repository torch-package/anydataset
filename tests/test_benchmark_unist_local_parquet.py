from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as parquet
import pytest

from scripts.benchmark_unist_local_parquet import LocalUnistSelection


def _row(index: int) -> dict[str, Any]:
    values = {
        "source_glm": [index + 1, index + 2],
        "source_bicodec": [index + 3],
        "target_glm": [index + 4, index + 5, index + 6],
        "target_bicodec": [index + 7],
        "bicodec_global": [index + 8, index + 9],
    }
    return {
        "id": f"row-{index}",
        "transcription": f"source {index}",
        "translation": f"target {index}",
        **values,
        "src_lang": "eng",
        "tgt_lang": "cmn",
        "source_glm_len": len(values["source_glm"]),
        "target_glm_len": len(values["target_glm"]),
        "source_bicodec_len": len(values["source_bicodec"]),
        "target_bicodec_len": len(values["target_bicodec"]),
    }


def _write_shard(path: Path, indexes: list[int]) -> None:
    parquet.write_table(pa.Table.from_pylist([_row(index) for index in indexes]), path)


def _write_arrow_shard(path: Path, indexes: list[int]) -> None:
    table = pa.Table.from_pylist([_row(index) for index in indexes])
    with pa.OSFile(str(path), "wb") as sink:
        with ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table, max_chunksize=1)


def test_local_unist_selection_maps_global_rows_across_shards(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_shard(snapshot / "train-00000.parquet", [0, 1, 2])
    _write_shard(snapshot / "train-00001.parquet", [3, 4, 5])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<4I", 0, 2, 3, 5))

    dataset = LocalUnistSelection(snapshot=snapshot, selection_index=selection)
    try:
        assert len(dataset) == 4
        assert dataset.sample_id(2) == "spec:6c49530917473632:3"
        assert len(dataset[1]) == 4
        assert dataset._raw(2)["id"] == "row-3"
        assert dataset._raw(3)["id"] == "row-5"
        dataset._raw(0)
        dataset._raw(2)
        dataset._raw(3)
        assert len(dataset._tables) <= 2
    finally:
        dataset.close()


def test_local_unist_selection_rejects_source_index_outside_snapshot(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_shard(snapshot / "train-00000.parquet", [0, 1])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<I", 2))

    dataset = LocalUnistSelection(snapshot=snapshot, selection_index=selection)
    try:
        with pytest.raises(IndexError, match="beyond the cached snapshot shards"):
            dataset._raw(0)
    finally:
        dataset.close()


def test_local_unist_selection_rejects_malformed_selection_index(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_shard(snapshot / "train-00000.parquet", [0])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(b"bad")

    with pytest.raises(ValueError, match="uint32"):
        LocalUnistSelection(snapshot=snapshot, selection_index=selection)


def test_local_unist_selection_rejects_non_contiguous_shards(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_shard(snapshot / "train-00000.parquet", [0])
    _write_shard(snapshot / "train-00002.parquet", [2])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<I", 0))

    with pytest.raises(ValueError, match="contiguous"):
        LocalUnistSelection(snapshot=snapshot, selection_index=selection)


def test_local_unist_selection_validates_of_shard_totals(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_shard(snapshot / "train-00000-of-00003.parquet", [0])
    _write_shard(snapshot / "train-00001-of-00003.parquet", [1])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<I", 0))

    with pytest.raises(ValueError, match="filename totals"):
        LocalUnistSelection(snapshot=snapshot, selection_index=selection)


def test_local_unist_selection_accepts_of_shard_names(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_shard(snapshot / "train-00000-of-00002.parquet", [0])
    _write_shard(snapshot / "train-00001-of-00002.parquet", [1])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<2I", 0, 1))

    dataset = LocalUnistSelection(snapshot=snapshot, selection_index=selection)
    try:
        assert dataset._raw(1)["id"] == "row-1"
    finally:
        dataset.close()


def test_local_unist_selection_reads_hf_arrow_stream_shards(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_arrow_shard(snapshot / "uni_st-train-00000-of-00002.arrow", [0, 1, 2])
    _write_arrow_shard(snapshot / "uni_st-train-00001-of-00002.arrow", [3, 4, 5])
    (snapshot / "dataset_info.json").write_text(
        '{"splits":{"train":{"shard_lengths":[3,3]}}}'
    )
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<4I", 0, 2, 3, 5))

    dataset = LocalUnistSelection(snapshot=snapshot, selection_index=selection)
    try:
        assert len(dataset) == 4
        assert dataset.sample_id(2) == "spec:6c49530917473632:3"
        assert dataset._raw(1)["id"] == "row-2"
        assert dataset._raw(2)["id"] == "row-3"
        assert len(dataset[3]) == 4
    finally:
        dataset.close()


def test_local_unist_selection_counts_arrow_batches_without_metadata(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_arrow_shard(snapshot / "train-00000.arrow", [0, 1])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<I", 1))

    dataset = LocalUnistSelection(snapshot=snapshot, selection_index=selection)
    try:
        assert dataset._raw(0)["id"] == "row-1"
    finally:
        dataset.close()


def test_local_unist_selection_rejects_stale_arrow_shard_lengths(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_arrow_shard(snapshot / "uni_st-train-00000-of-00001.arrow", [0, 1])
    (snapshot / "dataset_info.json").write_text(
        '{"splits":{"train":{"shard_lengths":[1]}}}'
    )
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<I", 0))

    dataset = LocalUnistSelection(snapshot=snapshot, selection_index=selection)
    try:
        with pytest.raises(ValueError, match="row count does not match"):
            dataset._raw(0)
    finally:
        dataset.close()


@pytest.mark.parametrize("indexes", ([0, 0], [1, 0]))
def test_local_unist_selection_optional_validation_rejects_bad_order(
    tmp_path: Path,
    indexes: list[int],
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_shard(snapshot / "train-00000.parquet", [0, 1])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack(f"<{len(indexes)}I", *indexes))

    with pytest.raises(ValueError, match="strictly increasing"):
        LocalUnistSelection(
            snapshot=snapshot,
            selection_index=selection,
            validate_selection=True,
        )


def test_local_unist_selection_optional_validation_rejects_out_of_range(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_shard(snapshot / "train-00000.parquet", [0, 1])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<I", 2))

    with pytest.raises(ValueError, match="beyond the cached snapshot"):
        LocalUnistSelection(
            snapshot=snapshot,
            selection_index=selection,
            validate_selection=True,
        )


def test_local_unist_selection_close_is_idempotent_and_releases_tables(
    tmp_path: Path,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    _write_shard(snapshot / "train-00000.parquet", [0])
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<I", 0))

    dataset = LocalUnistSelection(snapshot=snapshot, selection_index=selection)
    dataset._raw(0)
    assert dataset._tables
    dataset.close()
    dataset.close()

    assert not dataset._tables
    with pytest.raises(RuntimeError, match="closed"):
        dataset._raw(0)


def test_metadata_projects_numeric_columns_without_parsing_payload(
    tmp_path, monkeypatch
):
    from anydataset.types import Role, Modality, AudioView

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    rows = [_row(i) for i in range(4)]
    for i, row in enumerate(rows):
        row["source_glm_len"] = i + 10
    parquet.write_table(pa.Table.from_pylist(rows), snapshot / "train-00000.parquet")
    selection = tmp_path / "indices.u32"
    selection.write_bytes(struct.pack("<3I", 0, 2, 3))
    dataset = LocalUnistSelection(snapshot=snapshot, selection_index=selection)
    monkeypatch.setattr(dataset, "_raw", lambda *_: pytest.fail("payload read"))
    key = (Role.SOURCE, Modality.AUDIO, AudioView.GLM4, "num_frames")
    try:
        facts = dataset.metadata.read_many([2, 0, 1, 2], fields=[key])
        assert facts[key].values.tolist() == [13, 10, 12, 13]
        assert not facts[key].values.flags.writeable
        assert not dataset._tables
        assert all(
            name.endswith("_len")
            for table in dataset._metadata_tables.values()
            for name in table.column_names
        )
    finally:
        dataset.close()
    assert facts[key].values.tolist() == [13, 10, 12, 13]
