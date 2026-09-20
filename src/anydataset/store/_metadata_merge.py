"""Merge stored facts using manifest row ordinals without opening sample payloads."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from heapq import merge
from itertools import islice
from pathlib import Path

import numpy as np

from ..dataset.metadata import Column
from ._discovery import read_store_manifest
from ._metadata import MetadataCatalogWriter
from ._metadata_capture import bind_store, open_store
from .manifest.io import ManifestParquetCache, read_samples_manifest


def merge_metadata(
    root: Path,
    stores: tuple[Path, ...],
    offsets: tuple[int, ...],
    *,
    dataset_id: str,
    start: int,
    stop: int | None,
    count: int,
) -> bool:
    present = [(store / "metadata").exists() for store in stores]
    if not any(present):
        return False
    if not all(present):
        raise ValueError(
            "Cannot merge stores with missing metadata; prepare identical schemas explicitly."
        )
    with ExitStack() as stack:
        readers = []
        for store in stores:
            manifest = read_store_manifest(store)
            reader = open_store(store, manifest.dataset_id, manifest.sample_count)
            stack.callback(reader.close)
            readers.append(reader)
        fields = readers[0].fields
        if any(reader.fields != fields for reader in readers):
            raise ValueError("Merged stores must have identical metadata schemas.")
        writer = MetadataCatalogWriter(
            root / "metadata", fields, capacity=readers[0].capacity
        )
        stack.callback(writer.close)
        cache = ManifestParquetCache(max_open_files=max(1, len(stores)))
        stack.callback(cache.close)

        def rows(number: int) -> Iterator[tuple[int, int, int]]:
            # Manifest indexes can be sparse, so they are never used as column offsets.
            for ordinal, entry in enumerate(
                read_samples_manifest(stores[number], cache=cache)
            ):
                index = entry.sample_index + offsets[number]
                if stop is not None and index >= stop:
                    break
                if index >= start:
                    yield index, number, ordinal

        ordered = merge(*(rows(number) for number in range(len(stores))))
        try:
            while batch := tuple(islice(ordered, 512)):
                columns = {
                    field.key: Column(
                        np.empty((len(batch), *field.shape), dtype=field.dtype),
                        np.empty(len(batch), dtype=np.bool_)
                        if field.nullable
                        else None,
                    )
                    for field in fields
                }
                groups: dict[int, list[tuple[int, int]]] = {}
                for slot, (_index, number, ordinal) in enumerate(batch):
                    groups.setdefault(number, []).append((slot, ordinal))
                for number, slots in groups.items():
                    positions = [slot for slot, _ordinal in slots]
                    selected = readers[number].read_many(
                        [ordinal for _slot, ordinal in slots]
                    )
                    for key, column in selected.items():
                        columns[key].values[positions] = column.values
                        valid = columns[key].valid
                        if valid is not None:
                            valid[positions] = column.valid
                writer.write(columns)
        finally:
            ordered.close()
        if writer.seal() != count:
            raise ValueError("Merged metadata does not match sample coverage.")
        bind_store(root, dataset_id, count)
    return True
