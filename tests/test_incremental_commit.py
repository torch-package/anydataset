from __future__ import annotations

from pathlib import Path
from unittest import mock

from anydataset.store.manifest import io as manifest_io
from anydataset.store.part.commit import commit_store_fragments
from anydataset.store.part.writer import DatasetFragmentWriter
from anydataset.store.paths import samples_parquet_path, view_manifest_parquet_path
from anydataset.types import Modality, Role, TextItem, TextView


def _text_sample(index: int) -> dict[tuple[Role, Modality], TextItem]:
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: f"text-{index}"},
        )
    }


def test_incremental_fragment_commit_reads_only_suffix_row_groups(
    tmp_path: Path,
) -> None:
    fragments = tmp_path / "fragments"
    fragment = fragments / "batch-000000000000-000000008191-source"
    sample_count = 8192
    split = 4096
    DatasetFragmentWriter(
        fragment,
        dataset_id="incremental",
        fragment_id=fragment.name,
        max_shard_samples=sample_count,
        provenance={"input_id": "source-v1"},
    ).write(
        tuple(
            (index, f"source-{index}", _text_sample(index))
            for index in range(sample_count)
        )
    )

    # Build the first segment so the fragment receives its immutable payload
    # validation certificate.  The second commit then exercises the warm,
    # append-only suffix path.
    commit_store_fragments(
        tmp_path / "first",
        fragments,
        dataset_id="incremental",
        expected_sample_count=split,
        max_shard_samples=sample_count,
        provenance={"input_id": "source-v1"},
        fragment_paths=(fragment,),
    )

    sample_path = samples_parquet_path(fragment)
    view = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
    view_path = view_manifest_parquet_path(fragment, view)
    with mock.patch.object(
        manifest_io,
        "_read_manifest_rows",
        wraps=manifest_io._read_manifest_rows,
    ) as read_rows:
        commit_store_fragments(
            tmp_path / "second",
            fragments,
            dataset_id="incremental",
            sample_start=split,
            expected_sample_count=sample_count - split,
            max_shard_samples=sample_count,
            provenance={"input_id": "source-v1"},
            fragment_paths=(fragment,),
        )

    source_row_groups: dict[Path, list[int]] = {
        sample_path: [],
        view_path: [],
    }
    for call in read_rows.call_args_list:
        path = Path(call.args[0]).resolve()
        if path not in source_row_groups:
            continue
        row_group = call.kwargs.get("row_group")
        if row_group is not None:
            source_row_groups[path].append(row_group)

    assert source_row_groups[sample_path] == [1]
    assert source_row_groups[view_path] == [1]
