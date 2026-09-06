#!/usr/bin/env python3
"""Run the cost benchmark against a cached UniST Parquet snapshot.

This adapter is for disconnected benchmark hosts whose Hugging Face cache has
the Parquet shards but not the dataset-builder source file. It preserves the
published all-fields-nonempty selection and delegates every measurement to
``benchmark_cost_producer_ddp``.
"""

from __future__ import annotations

import mmap
import os
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow.parquet as parquet
from torch.utils.data import Dataset

from anydataset.presets.unist import UniST

from benchmark_cost_producer_ddp import main
import benchmark_cost_producer_ddp as benchmark


_COLUMN_NAMES = (
    "id",
    "transcription",
    "translation",
    "source_glm",
    "source_bicodec",
    "target_glm",
    "target_bicodec",
    "bicodec_global",
    "src_lang",
    "tgt_lang",
    "source_glm_len",
    "target_glm_len",
    "source_bicodec_len",
    "target_bicodec_len",
)
_SOURCE_SPEC_ID = "6c49530917473632"
_UNIVERSE_ID = "unist-selection:6c49530917473632:all-fields-nonempty-v2"


class LocalUnistSelection(Dataset[Any]):
    """Read accepted UniST rows from the first local Parquet shard.

    The benchmark intentionally uses a bounded prefix. The published index is
    consulted for every position, while the first shard is decoded once and
    guarded so a caller cannot mistake this adapter for a full random reader.
    """

    def __init__(self, *, snapshot: Path, selection_index: Path) -> None:
        paths = sorted(snapshot.rglob("train-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"no UniST Parquet shards under {snapshot}")
        parquet_file = parquet.ParquetFile(paths[0])
        source_row_count = parquet_file.metadata.num_rows
        if source_row_count is None or source_row_count <= 0:
            raise ValueError(f"UniST Parquet shard has no rows: {paths[0]}")
        self._index_file = selection_index.open("rb")
        index_size = selection_index.stat().st_size
        if index_size == 0 or index_size % 4:
            raise ValueError("UniST selection index must contain non-empty uint32 rows")
        self._accepted_row_count = index_size // 4
        self._source_row_count = source_row_count
        self._indexes = mmap.mmap(self._index_file.fileno(), 0, access=mmap.ACCESS_READ)
        self._table = parquet_file.read(columns=list(_COLUMN_NAMES))
        self._parse = UniST(split="train").parse_fn
        self.spec = SimpleNamespace(id=_SOURCE_SPEC_ID)

    def __len__(self) -> int:
        return self._accepted_row_count

    def _source_index(self, index: int) -> int:
        position = index if index >= 0 else len(self) + index
        if position < 0 or position >= self._accepted_row_count:
            raise IndexError("UniST selection index out of range")
        source = struct.unpack_from("<I", self._indexes, position * 4)[0]
        if source >= self._source_row_count:
            raise IndexError(
                "benchmark prefix crossed the first Parquet shard; "
                "use a smaller --prefix-count"
            )
        return source

    def _raw(self, index: int) -> dict[str, Any]:
        source = self._source_index(index)
        return {name: self._table[name][source].as_py() for name in _COLUMN_NAMES}

    def __getitem__(self, index: int) -> Any:
        return self._parse(self._raw(index))

    def __getitems__(self, indexes: list[int]) -> list[Any]:
        return [self[index] for index in indexes]

    def sample_id(self, index: int) -> str:
        # Match AnyDataset's source-position identity so this offline reader
        # has the same lineage as the published selection view.
        return f"spec:{_SOURCE_SPEC_ID}:{self._source_index(index)}"

    def universe_id(self) -> str:
        return _UNIVERSE_ID

    def close(self) -> None:
        self._indexes.close()
        self._index_file.close()


def _factory(*, snapshot: Path, selection_index: Path):
    def create(*, split: str) -> LocalUnistSelection:
        if split != "train":
            raise ValueError("local UniST benchmark adapter only supports train")
        return LocalUnistSelection(
            snapshot=snapshot,
            selection_index=selection_index,
        )

    return create


def run() -> int:
    snapshot = Path(os.environ["UNIST_PARQUET_SNAPSHOT"]).expanduser()
    selection_index = Path(os.environ["UNIST_SELECTION_INDEX"]).expanduser()
    benchmark.factory_from_path = lambda _path: _factory(
        snapshot=snapshot,
        selection_index=selection_index,
    )
    return main()


if __name__ == "__main__":
    raise SystemExit(run())
