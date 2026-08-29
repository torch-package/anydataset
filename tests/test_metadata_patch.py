from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from anydataset.permissions import WritePermissions
from anydataset.store import metadata as store_metadata
from anydataset.store import (
    DatasetWriter,
    ItemMetadataPatch,
    MetadataPatchSummary,
    patch_item_metadata,
)
from anydataset.store.manifest.io import read_samples_manifest
from anydataset.store.manifest.io import write_samples_manifest
from anydataset.store.manifest.schema import (
    DatasetManifest,
    SampleManifestEntry,
    STORE_SCHEMA_VERSION,
    dataset_manifest_dict,
)
from anydataset.store.jsonio import write_json
from anydataset.store.paths import samples_parquet_path
from anydataset.store.paths import dataset_ready_path
from anydataset.store.reader import read_store_dataset
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Lang,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)


def test_patch_item_metadata_updates_skips_and_serializes_summary(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    patches = (
        ItemMetadataPatch(
            sample_id=_sample_id(store, 0),
            sample_index=0,
            ref=(Role.DEFAULT, Modality.AUDIO),
            values={AudioMeta.DURATION.value: 0.25},
        ),
        ItemMetadataPatch(
            sample_id=_sample_id(store, 1),
            sample_index=1,
            ref=(Role.DEFAULT, Modality.TEXT),
            values={TextMeta.LANG.value: "en"},
        ),
    )

    summary = patch_item_metadata(store, patches)

    assert summary == MetadataPatchSummary(
        sample_count=2,
        patch_count=2,
        updated=1,
        skipped=1,
        mismatched=0,
    )
    assert summary.to_dict() == {
        "sample_count": 2,
        "patch_count": 2,
        "updated": 1,
        "skipped": 1,
        "mismatched": 0,
    }
    audio = tuple(read_samples_manifest(store))[0].item((Role.DEFAULT, Modality.AUDIO))
    assert audio is not None
    assert audio[1][AudioMeta.DURATION.value] == 0.25


def test_patch_item_metadata_applies_explicit_permissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(tmp_path)
    store.chmod(0o711)
    permissions = WritePermissions(file=0o640, directory=0o750)
    cache_permissions = WritePermissions(file=0o600, directory=0o700)
    temporary_modes: list[int] = []
    write_samples_manifest = store_metadata.write_samples_manifest

    def write_with_mode_check(*args: object, **kwargs: object) -> None:
        temporary_modes.append(stat.S_IMODE(Path(args[0]).stat().st_mode))
        write_samples_manifest(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store_metadata, "write_samples_manifest", write_with_mode_check)
    patch = ItemMetadataPatch(
        sample_id=_sample_id(store, 0),
        sample_index=0,
        ref=(Role.DEFAULT, Modality.AUDIO),
        values={AudioMeta.DURATION.value: 0.25},
    )

    previous_umask = os.umask(0o027)
    try:
        patch_item_metadata(
            store,
            (patch,),
            permissions=permissions,
            cache_permissions=cache_permissions,
        )
    finally:
        os.umask(previous_umask)

    assert temporary_modes == [0o700]
    assert stat.S_IMODE(store.stat().st_mode) == 0o711
    assert stat.S_IMODE(samples_parquet_path(store).stat().st_mode) == permissions.file
    assert (
        stat.S_IMODE((store / ".metadata-patch.lock").stat().st_mode)
        == permissions.file
    )
    # Metadata patching opens a lightweight reader to obtain the row count.
    # The default reader deliberately skips the persistent sample-index
    # validation pass, so passing cache permissions must not reintroduce a
    # full-manifest scan or create a validation cache as a side effect.
    assert not (tmp_path / "anydataset-home" / "cache").exists()


def test_patch_item_metadata_rejects_invalid_permissions_before_io(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError, match="permissions must be"):
        patch_item_metadata(
            tmp_path / "missing",
            (),
            permissions=object(),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="permissions must be"):
        patch_item_metadata(
            tmp_path / "missing",
            (),
            cache_permissions=object(),  # type: ignore[arg-type]
        )


def test_patch_item_metadata_conflict_is_atomic_by_default(tmp_path: Path) -> None:
    store = _store(tmp_path)
    before = samples_parquet_path(store).read_bytes()

    with pytest.raises(ValueError, match="conflicts at key 'lang'"):
        patch_item_metadata(
            store,
            (
                ItemMetadataPatch(
                    sample_id=_sample_id(store, 0),
                    sample_index=0,
                    ref=(Role.DEFAULT, Modality.AUDIO),
                    values={AudioMeta.DURATION.value: 0.25},
                ),
                ItemMetadataPatch(
                    sample_id=_sample_id(store, 1),
                    sample_index=1,
                    ref=(Role.DEFAULT, Modality.TEXT),
                    values={TextMeta.LANG.value: "zh"},
                ),
            ),
        )

    assert samples_parquet_path(store).read_bytes() == before


def test_patch_item_metadata_can_skip_or_overwrite_conflicts(tmp_path: Path) -> None:
    store = _store(tmp_path)
    patch = ItemMetadataPatch(
        sample_id=_sample_id(store, 1),
        sample_index=1,
        ref=(Role.DEFAULT, Modality.TEXT),
        values={TextMeta.LANG.value: "zh"},
    )

    skipped = patch_item_metadata(store, (patch,), on_mismatch="skip")
    assert skipped.updated == 0
    assert skipped.skipped == 0
    assert skipped.mismatched == 1

    overwritten = patch_item_metadata(store, (patch,), on_mismatch="overwrite")
    assert overwritten.updated == 1
    assert overwritten.mismatched == 1
    text = tuple(read_samples_manifest(store))[1].item((Role.DEFAULT, Modality.TEXT))
    assert text is not None
    assert text[1][TextMeta.LANG.value] == "zh"


def test_patch_item_metadata_rejects_late_identity_error_without_replacement(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    before = samples_parquet_path(store).read_bytes()
    patches = (
        ItemMetadataPatch(
            sample_id=_sample_id(store, 0),
            sample_index=0,
            ref=(Role.DEFAULT, Modality.AUDIO),
            values={AudioMeta.DURATION.value: 0.25},
        ),
        ItemMetadataPatch(
            sample_id="wrong-id",
            sample_index=1,
            ref=(Role.DEFAULT, Modality.TEXT),
            values={TextMeta.LANG.value: "en"},
        ),
    )

    with pytest.raises(ValueError, match="does not match manifest sample_id"):
        patch_item_metadata(store, patches)

    assert samples_parquet_path(store).read_bytes() == before


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_patch_item_metadata_rejects_non_finite_json(
    tmp_path: Path,
    value: float,
) -> None:
    store = _store(tmp_path)
    before = samples_parquet_path(store).read_bytes()

    with pytest.raises(ValueError, match="NaN or infinity"):
        patch_item_metadata(
            store,
            (
                ItemMetadataPatch(
                    sample_id=_sample_id(store, 0),
                    sample_index=0,
                    ref=(Role.DEFAULT, Modality.AUDIO),
                    values={AudioMeta.DURATION.value: value},
                ),
            ),
        )

    assert samples_parquet_path(store).read_bytes() == before


def test_open_reader_keeps_one_manifest_snapshot_across_metadata_patch(
    tmp_path: Path,
) -> None:
    store = tmp_path / "snapshot-store"
    count = 4097
    ref = (Role.DEFAULT, Modality.TEXT)
    store.mkdir()
    write_json(
        store / "dataset.json",
        dataset_manifest_dict(
            DatasetManifest(
                dataset_id="metadata-snapshot-test",
                sample_count=count,
                schema_version=STORE_SCHEMA_VERSION,
            )
        ),
    )
    write_samples_manifest(
        store,
        (
            SampleManifestEntry(
                sample_id=f"sample-{index}",
                sample_index=index,
                items=((ref, {}),),
            )
            for index in range(count)
        ),
    )
    dataset_ready_path(store).touch()
    opened = read_store_dataset(store, views=())
    try:
        first = opened.cost_row(0).item(ref)
        assert first is not None and "revision" not in first[1]

        patch_item_metadata(
            store,
            (
                ItemMetadataPatch("sample-0", 0, ref, {"revision": 1}),
                ItemMetadataPatch("sample-4096", 4096, ref, {"revision": 1}),
            ),
        )

        last = opened.cost_row(4096).item(ref)
        assert last is not None and "revision" not in last[1]
    finally:
        opened.close()

    with read_store_dataset(store, views=()) as reopened:
        first = reopened.cost_row(0).item(ref)
        last = reopened.cost_row(4096).item(ref)
        assert first is not None and first[1]["revision"] == 1
        assert last is not None and last[1]["revision"] == 1


def _store(tmp_path: Path) -> Path:
    store = tmp_path / "store"
    DatasetWriter(store, dataset_id="metadata-patch-test").write(
        (
            _sample(0, lang=None),
            _sample(1, lang=Lang.EN),
        )
    )
    return store


def _sample(index: int, *, lang: Lang | None) -> dict[tuple[Role, Modality], object]:
    text_meta = {} if lang is None else {TextMeta.LANG: lang}
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: ([[float(index)]], 4)},
        ),
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: str(index)},
            meta=text_meta,
        ),
    }


def _sample_id(store: Path, index: int) -> str:
    return tuple(read_samples_manifest(store))[index].sample_id


def _assert_tree_modes(
    root: Path,
    permissions: WritePermissions,
    *,
    umask: int,
) -> None:
    assert root.is_dir()
    for path in (root, *root.rglob("*")):
        requested = permissions.directory if path.is_dir() else permissions.file
        expected = requested & ~umask
        assert stat.S_IMODE(path.stat().st_mode) == expected, path
