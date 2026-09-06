from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pyarrow as pa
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
        with pytest.raises(IndexError, match="beyond the cached Parquet shards"):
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
