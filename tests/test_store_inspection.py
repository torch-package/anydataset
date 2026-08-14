from __future__ import annotations

import json
import pickle
import warnings
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from anydataset import AnyDataset
from anydataset.store import DatasetWriter, StoreInfo, inspect_store
from anydataset.types import AudioView, Modality, Role, TextItem, TextView


def _write_text_store(root: Path) -> None:
    DatasetWriter(root, dataset_id="toy-store", split="train").write(
        [
            {
                (Role.DEFAULT, Modality.TEXT): TextItem(
                    views={TextView.TEXT: "hello"}
                )
            }
        ]
    )


def _read_manifest(root: Path) -> dict[str, object]:
    value = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _write_manifest(root: Path, value: dict[str, object]) -> None:
    (root / "dataset.json").write_text(
        json.dumps(value, sort_keys=True),
        encoding="utf-8",
    )


def _text_view_dir(root: Path) -> Path:
    return root / Role.DEFAULT.value / Modality.TEXT.value / TextView.TEXT.value


def test_inspect_store_returns_stable_metadata_without_opening_rows(
    tmp_path: Path,
) -> None:
    root = tmp_path / "store"
    provenance = {
        "input_id": "input-v1",
        "provider_id": "provider-v1",
        "output_id": "output-v1",
    }
    DatasetWriter(
        root,
        dataset_id="toy-store",
        split="train",
        provenance=provenance,
    ).write([])

    info = inspect_store(root)

    assert info == StoreInfo(
        root=root.resolve(),
        dataset_id="toy-store",
        split="train",
        sample_count=0,
        schema_version=3,
        provenance=provenance,
        views=(),
    )
    assert info.sealed
    with pytest.raises(TypeError):
        info.provenance["input_id"] = "changed"  # type: ignore[index]


def test_inspect_store_reports_published_views(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _write_text_store(root)

    info = inspect_store(root)

    assert info.sample_count == 1
    assert info.views == ((Role.DEFAULT, Modality.TEXT, TextView.TEXT),)


def test_inspect_store_preserves_manifest_dataset_id_contract(tmp_path: Path) -> None:
    root = tmp_path / "store"
    DatasetWriter(root, dataset_id="").write([])

    assert inspect_store(root).dataset_id == ""


def test_store_info_fields_are_immutable(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _write_text_store(root)
    info = inspect_store(root)

    with pytest.raises(FrozenInstanceError):
        info.dataset_id = "changed"
    with pytest.raises(FrozenInstanceError):
        info.views = ()


def test_store_info_pickle_round_trip_preserves_immutability(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _write_text_store(root)
    info = inspect_store(root)

    restored = pickle.loads(pickle.dumps(info))

    assert isinstance(restored, StoreInfo)
    assert restored == info
    assert restored.sealed
    with pytest.raises(TypeError):
        restored.provenance["input_id"] = "changed"  # type: ignore[index]


def test_inspect_store_requires_explicit_legacy_policy(tmp_path: Path) -> None:
    root = tmp_path / "store"
    DatasetWriter(root, dataset_id="legacy-store").write([])
    manifest = _read_manifest(root)
    manifest["schema_version"] = 2
    del manifest["provenance"]
    _write_manifest(root, manifest)

    with pytest.raises(ValueError, match="schema_version 2 is legacy"):
        inspect_store(root)

    with pytest.warns(RuntimeWarning, match="schema_version 2"):
        warned = inspect_store(root, legacy_policy="warn")
    assert warned.schema_version == 2
    assert dict(warned.provenance) == {}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        allowed = inspect_store(root, legacy_policy="allow")
    assert allowed.schema_version == 2
    assert dict(allowed.provenance) == {}


def test_inspect_store_rejects_a_missing_root(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        inspect_store(tmp_path / "missing")


@pytest.mark.parametrize("filename", ["dataset.json", "samples.parquet"])
def test_inspect_store_requires_canonical_metadata_files(
    tmp_path: Path,
    filename: str,
) -> None:
    root = tmp_path / "store"
    DatasetWriter(root, dataset_id="toy-store").write([])
    (root / filename).unlink()

    with pytest.raises(FileNotFoundError):
        inspect_store(root)


def test_inspect_store_rejects_invalid_manifest_values(tmp_path: Path) -> None:
    root = tmp_path / "store"
    DatasetWriter(root, dataset_id="toy-store").write([])
    manifest = _read_manifest(root)
    manifest["sample_count"] = 0.0
    _write_manifest(root, manifest)

    with pytest.raises(ValueError, match="sample_count"):
        inspect_store(root)


def test_inspect_store_rejects_sample_manifest_count_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "store"
    DatasetWriter(root, dataset_id="toy-store").write([])
    manifest = _read_manifest(root)
    manifest["sample_count"] = 1
    _write_manifest(root, manifest)

    with pytest.raises(ValueError, match="row count must match"):
        inspect_store(root)


def test_store_info_reuses_manifest_and_view_contracts(tmp_path: Path) -> None:
    root = tmp_path / "store"
    with pytest.raises(ValueError, match="expected 2 or 3"):
        StoreInfo(root, "toy-store", None, 0, 999, {}, ())
    with pytest.raises(ValueError, match="unsupported field"):
        StoreInfo(root, "toy-store", None, 0, 3, {"unexpected": "value"}, ())
    with pytest.raises(TypeError, match="audio view enum"):
        StoreInfo(
            root,
            "toy-store",
            None,
            0,
            3,
            {},
            ((Role.DEFAULT, Modality.AUDIO, TextView.TEXT),),
        )


def test_store_info_orders_views_and_rejects_duplicates(tmp_path: Path) -> None:
    root = tmp_path / "store"
    text = (Role.DEFAULT, Modality.TEXT, TextView.TEXT)
    audio = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)

    info = StoreInfo(root, "toy-store", None, 0, 3, {}, (text, audio))
    assert info.views == (audio, text)

    with pytest.raises(ValueError, match="must not contain duplicates"):
        StoreInfo(root, "toy-store", None, 0, 3, {}, (text, text))


def test_inspect_store_rejects_an_unpublished_view(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _write_text_store(root)
    (_text_view_dir(root) / ".ready").unlink()

    with pytest.raises(ValueError, match="view is not ready"):
        inspect_store(root)


def test_inspect_store_requires_a_published_view_manifest(tmp_path: Path) -> None:
    root = tmp_path / "store"
    _write_text_store(root)
    manifest = _text_view_dir(root) / "manifest.parquet"
    manifest.unlink()

    with pytest.raises(FileNotFoundError, match="manifest.parquet"):
        inspect_store(root)


def test_inspect_store_requires_a_sealed_store(tmp_path: Path) -> None:
    root = tmp_path / "store"
    root.mkdir()

    with pytest.raises(ValueError, match="not ready"):
        inspect_store(root)


def test_anydataset_store_context_closes_the_physical_reader(tmp_path: Path) -> None:
    root = tmp_path / "store"
    DatasetWriter(root, dataset_id="toy-store").write([])
    dataset = AnyDataset.from_store(root)

    with dataset as opened:
        physical = opened.dataset
        assert not physical.closed

    assert physical.closed
