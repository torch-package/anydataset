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
import re
import struct
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow.parquet as parquet
from torch.utils.data import Dataset

from anydataset.presets.unist import UniST

try:
    from .benchmark_cost_producer_ddp import main
    from . import benchmark_cost_producer_ddp as benchmark
except ImportError:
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
_TABLE_CACHE_SIZE = 2
_TRAIN_SHARD_RE = re.compile(r"^train-(\d+)(?:-of-(\d+))?\.parquet$")


def _discover_train_shards(snapshot: Path) -> tuple[Path, ...]:
    """Return a complete, canonically numbered train shard sequence."""

    paths = sorted(snapshot.glob("train-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no UniST Parquet shards under {snapshot}")

    entries: list[tuple[int, int | None, Path]] = []
    for path in paths:
        match = _TRAIN_SHARD_RE.fullmatch(path.name)
        if match is None:
            raise ValueError(
                "UniST train shard has an invalid filename; expected "
                f"train-<index>[-of-<total>].parquet: {path.name!r}"
            )
        index = int(match.group(1))
        total = None if match.group(2) is None else int(match.group(2))
        entries.append((index, total, path))

    has_totals = {total is not None for _index, total, _path in entries}
    if len(has_totals) != 1:
        raise ValueError("UniST train shards must use one filename convention")
    entries.sort(key=lambda item: item[0])
    indexes = tuple(index for index, _total, _path in entries)
    expected = tuple(range(len(entries)))
    if indexes != expected:
        raise ValueError(
            "UniST train shard indexes must be contiguous starting at zero: "
            f"found={indexes!r}"
        )

    if has_totals == {True}:
        totals = {total for _index, total, _path in entries}
        if len(totals) != 1:
            raise ValueError("UniST train shard totals must agree")
        declared_total = next(iter(totals))
        if declared_total is None or declared_total != len(entries):
            raise ValueError(
                "UniST train shard count does not match filename totals: "
                f"declared={declared_total!r}, actual={len(entries)}"
            )
    return tuple(path for _index, _total, path in entries)


class LocalUnistSelection(Dataset[Any]):
    """Read accepted UniST rows from a local Parquet snapshot.

    The published selection index stores global source positions. Parquet
    shards are opened lazily and only a small number of decoded tables are
    retained, so a bounded benchmark prefix may cross shard boundaries without
    loading the full UniST snapshot into memory.
    """

    def __init__(
        self,
        *,
        snapshot: Path,
        selection_index: Path,
        validate_selection: bool = False,
    ) -> None:
        if type(validate_selection) is not bool:
            raise TypeError("validate_selection must be a boolean")
        paths = _discover_train_shards(snapshot)
        self._index_file = selection_index.open("rb")
        try:
            index_size = selection_index.stat().st_size
            if index_size == 0 or index_size % 4:
                raise ValueError(
                    "UniST selection index must contain non-empty uint32 rows"
                )
            self._accepted_row_count = index_size // 4
            self._indexes = mmap.mmap(
                self._index_file.fileno(), 0, access=mmap.ACCESS_READ
            )
            self._shards = paths
            starts = [0]
            for path in self._shards:
                with parquet.ParquetFile(path) as parquet_file:
                    rows = parquet_file.metadata.num_rows
                if rows is None or rows <= 0:
                    raise ValueError(f"UniST Parquet shard has no rows: {path}")
                starts.append(starts[-1] + rows)
            self._shard_starts = tuple(starts)
            self._source_row_count = starts[-1]
            self._tables: OrderedDict[int, Any] = OrderedDict()
            self._parse = UniST(split="train").parse_fn
            self.spec = SimpleNamespace(id=_SOURCE_SPEC_ID)
            self._closed = False
            if validate_selection:
                self._validate_selection()
        except BaseException:
            indexes = getattr(self, "_indexes", None)
            if indexes is not None:
                indexes.close()
            self._index_file.close()
            raise

    def __len__(self) -> int:
        return self._accepted_row_count

    def _source_index(self, index: int) -> int:
        if self._closed:
            raise RuntimeError("LocalUnistSelection is closed")
        position = index if index >= 0 else len(self) + index
        if position < 0 or position >= self._accepted_row_count:
            raise IndexError("UniST selection index out of range")
        source = struct.unpack_from("<I", self._indexes, position * 4)[0]
        if source >= self._source_row_count:
            raise IndexError(
                "UniST selection index points beyond the cached Parquet shards: "
                f"source_index={source}, source_rows={self._source_row_count}"
            )
        return source

    def _validate_selection(self) -> None:
        """Validate all selected source positions when explicitly requested."""

        previous = -1
        for position in range(self._accepted_row_count):
            source = struct.unpack_from("<I", self._indexes, position * 4)[0]
            if source >= self._source_row_count:
                raise ValueError(
                    "UniST selection index points beyond the cached Parquet "
                    f"shards: position={position}, source_index={source}, "
                    f"source_rows={self._source_row_count}"
                )
            if source <= previous:
                raise ValueError(
                    "UniST selection index source positions must be strictly "
                    f"increasing: position={position}, source_index={source}, "
                    f"previous={previous}"
                )
            previous = source

    def _table_for_source(self, source: int) -> tuple[Any, int]:
        if self._closed:
            raise RuntimeError("LocalUnistSelection is closed")
        shard = bisect_right(self._shard_starts, source) - 1
        table = self._tables.get(shard)
        if table is None:
            with parquet.ParquetFile(self._shards[shard]) as parquet_file:
                table = parquet_file.read(columns=list(_COLUMN_NAMES))
            self._tables[shard] = table
            self._tables.move_to_end(shard)
            while len(self._tables) > _TABLE_CACHE_SIZE:
                self._tables.popitem(last=False)
        else:
            self._tables.move_to_end(shard)
        return table, source - self._shard_starts[shard]

    def _raw(self, index: int) -> dict[str, Any]:
        source = self._source_index(index)
        table, local = self._table_for_source(source)
        return {name: table[name][local].as_py() for name in _COLUMN_NAMES}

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
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self._tables.clear()
        try:
            if not self._indexes.closed:
                self._indexes.close()
        finally:
            if not self._index_file.closed:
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
