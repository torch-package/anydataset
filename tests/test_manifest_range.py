from __future__ import annotations

from pathlib import Path

import pytest

from anydataset.store.manifest.io import (
    read_samples_manifest_range,
    read_view_manifest_range,
    write_samples_manifest,
    write_view_manifest,
)
from anydataset.store.manifest.schema import SampleManifestEntry, ViewManifestEntry
from anydataset.store.paths import samples_parquet_path, view_manifest_parquet_path
from anydataset.types import AudioView, Modality, Role


_ROW_GROUP_SIZE = 4096


def _remove_statistics(path: Path, *, row_group_size: int = _ROW_GROUP_SIZE) -> None:
    import pyarrow.parquet as parquet

    table = parquet.read_table(path)
    parquet.write_table(
        table,
        path,
        row_group_size=row_group_size,
        write_statistics=False,
    )


def test_sample_manifest_range_bounds_statistics_free_fallback(
    tmp_path: Path,
) -> None:
    root = tmp_path / "sample-store"
    count = _ROW_GROUP_SIZE * 2
    write_samples_manifest(
        root,
        (
            SampleManifestEntry(sample_id=f"sample-{index}", sample_index=index)
            for index in range(count)
        ),
    )
    _remove_statistics(samples_parquet_path(root))

    with pytest.raises(RuntimeError, match=r"more than 4096.*allow_scan=True"):
        tuple(read_samples_manifest_range(root, _ROW_GROUP_SIZE, _ROW_GROUP_SIZE + 1))

    entries = tuple(
        read_samples_manifest_range(
            root,
            _ROW_GROUP_SIZE,
            _ROW_GROUP_SIZE + 1,
            allow_scan=True,
        )
    )
    assert entries == (
        SampleManifestEntry(
            sample_id=f"sample-{_ROW_GROUP_SIZE}",
            sample_index=_ROW_GROUP_SIZE,
        ),
    )


def test_manifest_range_allows_exact_statistics_free_fallback_budget(
    tmp_path: Path,
) -> None:
    root = tmp_path / "exact-budget-store"
    row_group_size = _ROW_GROUP_SIZE // 2
    count = row_group_size * 2
    write_samples_manifest(
        root,
        (
            SampleManifestEntry(sample_id=f"sample-{index}", sample_index=index)
            for index in range(count)
        ),
    )
    _remove_statistics(samples_parquet_path(root), row_group_size=row_group_size)

    entries = tuple(
        read_samples_manifest_range(root, row_group_size, row_group_size + 1)
    )
    assert entries[0].sample_index == row_group_size


def test_view_manifest_range_bounds_statistics_free_fallback(
    tmp_path: Path,
) -> None:
    root = tmp_path / "view-store"
    view = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)
    count = _ROW_GROUP_SIZE * 2
    write_view_manifest(
        root,
        view,
        (
            ViewManifestEntry(
                role=Role.DEFAULT,
                modality=Modality.AUDIO,
                view=AudioView.WAVEFORM,
                sample_index=index,
                shard="000000.tar",
                key=f"sample-{index}.pt",
            )
            for index in range(count)
        ),
    )
    _remove_statistics(view_manifest_parquet_path(root, view))

    with pytest.raises(RuntimeError, match=r"more than 4096.*allow_scan=True"):
        tuple(
            read_view_manifest_range(root, view, _ROW_GROUP_SIZE, _ROW_GROUP_SIZE + 1)
        )

    entries = tuple(
        read_view_manifest_range(
            root,
            view,
            _ROW_GROUP_SIZE,
            _ROW_GROUP_SIZE + 1,
            allow_scan=True,
        )
    )
    assert len(entries) == 1
    assert entries[0].sample_index == _ROW_GROUP_SIZE
