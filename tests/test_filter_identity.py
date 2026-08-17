from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from anydataset import AnyDataset
from anydataset.filter.cache.identity import filter_identity
from anydataset.store import DatasetWriter
from anydataset.store.reader import read_store_dataset
from anydataset.types import Modality, Role, Source, TextItem, TextView


_TEXT = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
_SPEAKERS = (Role.DEFAULT, Modality.TEXT, TextView.SPEAKERS)


def _write_store(root: Path) -> None:
    DatasetWriter(root, dataset_id="filter-identity", split="train").write(
        [
            {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={
                        TextView.TEXT: "hello",
                        TextView.SPEAKERS: ("speaker-b", "speaker-a"),
                    }
                )
            }
        ]
    )


def test_direct_store_identity_preserves_physical_path_and_selected_view_order(
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    _write_store(root)
    selected = (_SPEAKERS, _TEXT)
    dataset = read_store_dataset(root, views=selected)
    try:
        spec = dataset.spec.to_dict()
        identity = filter_identity(dataset)
    finally:
        dataset.close()

    assert identity["spec"] == spec
    assert identity["views"] == [
        [Role.DEFAULT.value, Modality.TEXT.value, TextView.SPEAKERS.value],
        [Role.DEFAULT.value, Modality.TEXT.value, TextView.TEXT.value],
    ]


def test_physical_store_roots_have_distinct_filter_identities(tmp_path: Path) -> None:
    roots = (tmp_path / "left", tmp_path / "right")
    for root in roots:
        _write_store(root)
    datasets = tuple(read_store_dataset(root) for root in roots)
    try:
        identities = tuple(filter_identity(dataset) for dataset in datasets)
    finally:
        for dataset in datasets:
            dataset.close()

    assert identities[0] != identities[1]
    assert identities[0]["spec_id"] != identities[1]["spec_id"]


def test_anydataset_store_identity_uses_store_facade_metadata(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _write_store(root)
    dataset = AnyDataset.from_store(root, views=(_TEXT,))
    try:
        identity = filter_identity(dataset)
    finally:
        dataset.close()

    assert identity["spec"]["source"] == Source.STORE.value
    assert identity["spec"]["path"] == str(root)
    assert identity["views"] == [
        [Role.DEFAULT.value, Modality.TEXT.value, TextView.TEXT.value]
    ]


def test_legacy_store_reader_cannot_create_filter_identity(tmp_path: Path) -> None:
    root = tmp_path / "legacy"
    _write_store(root)
    manifest_path = root / "dataset.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 2
    del manifest["provenance"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dataset = read_store_dataset(root, legacy_policy="allow")
    try:
        with pytest.raises(ValueError, match="schema_version 2 is legacy"):
            filter_identity(dataset)
    finally:
        dataset.close()
