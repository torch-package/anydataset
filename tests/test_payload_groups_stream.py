from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import pytest

import anydataset.store.payload.groups as groups_module
from anydataset._io.files import stat_fingerprint
from anydataset.dataset._shuffle import shuffle_prefix
from anydataset.store.jsonio import write_json
from anydataset.store.paths import (
    payload_groups_path,
    samples_parquet_path,
    view_manifest_parquet_path,
)
from anydataset.store.reader import StoreDataset
import anydataset.store.reader as reader_module
from anydataset.types import AudioView, Modality, Role


_VIEW = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM)


def _write_sidecar(
    root: Path,
    raw_groups: list[list[list[int]]],
    *,
    checksum: str | None = None,
) -> None:
    samples = samples_parquet_path(root)
    manifest = view_manifest_parquet_path(root, _VIEW)
    samples.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    samples.write_bytes(b"samples")
    manifest.write_bytes(b"manifest")
    if checksum is None:
        checksum = groups_module._groups_checksum(raw_groups)
    write_json(
        payload_groups_path(root),
        {
            "version": groups_module.PAYLOAD_GROUPS_VERSION,
            "sample_count": sum(
                group[2] for bucket in raw_groups for group in bucket
            ),
            "fingerprints": {
                path.relative_to(root).as_posix(): list(
                    stat_fingerprint(path.stat())
                )
                for path in (samples, manifest)
            },
            "groups": raw_groups,
            "groups_sha256": checksum,
        },
    )


def test_large_sidecar_streams_before_tail_checksum_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_groups = [[[index, 1, 1]] for index in range(10_000)]
    _write_sidecar(tmp_path, raw_groups, checksum="0" * 64)
    assert groups_module.payload_groups_sidecar_is_large(tmp_path)

    monkeypatch.setattr(
        groups_module,
        "read_json",
        lambda _path: (_ for _ in ()).throw(
            AssertionError("large sidecar must not use eager read_json")
        ),
    )
    iterator = groups_module.iter_payload_groups_from_sidecar(
        tmp_path,
        10_000,
        (_VIEW,),
    )

    first = next(iterator)
    assert first == groups_module.PayloadGroup(0, 1, 1)
    with pytest.raises(ValueError, match="payload groups sidecar"):
        list(iterator)


def test_streamed_sidecar_matches_strict_groups_and_prefix(
    tmp_path: Path,
) -> None:
    raw_groups = [
        [[0, 4, 2]],
        [[1, 4, 2]],
        [[2, 4, 2]],
        [[3, 4, 2]],
    ]
    _write_sidecar(tmp_path, raw_groups)
    sidecar = groups_module.read_payload_groups(tmp_path)
    assert sidecar is not None
    strict = groups_module.groups_from_sidecar(
        tmp_path,
        8,
        (_VIEW,),
        sidecar,
    )
    assert strict is not None

    streamed = list(
        groups_module.iter_payload_groups_from_sidecar(
            tmp_path,
            8,
            (_VIEW,),
        )
    )
    assert streamed == [group for bucket in strict for group in bucket]

    prefix = list(
        groups_module.iter_payload_groups_from_sidecar(
            tmp_path,
            8,
            (_VIEW,),
            prefix=5,
        )
    )
    assert [group.indexes() for group in prefix] == [
        range(0, 8, 4),
        range(1, 5, 4),
        range(2, 6, 4),
        range(3, 7, 4),
    ]


def test_streamed_sidecar_rejects_recomputed_overlapping_groups(
    tmp_path: Path,
) -> None:
    raw_groups = [[[0, 1, 2]], [[0, 3, 2]]]
    _write_sidecar(tmp_path, raw_groups)
    with pytest.raises(ValueError, match="payload groups sidecar"):
        list(
            groups_module.iter_payload_groups_from_sidecar(
                tmp_path,
                4,
                (_VIEW,),
            )
        )


def test_store_shuffle_selects_streaming_path_for_large_sidecar(
    tmp_path: Path,
) -> None:
    class _Samples:
        def __len__(self) -> int:
            return 10_000

    class _Reader:
        root = tmp_path
        samples = _Samples()
        views = (_VIEW,)

        def _reader_lock_for_current_process(self):
            return nullcontext()

        def _ensure_open(self) -> None:
            return None

    streamed = mock.patch.object(
        reader_module,
        "iter_payload_groups_from_sidecar",
        return_value=iter((groups_module.PayloadGroup(0, 1, 1),)),
    )
    large = mock.patch.object(
        reader_module,
        "payload_groups_sidecar_is_large",
        return_value=True,
    )
    eager = mock.patch.object(
        reader_module,
        "payload_groups",
        side_effect=AssertionError("large sidecar used eager loader"),
    )
    with streamed as stream, large, eager:
        groups = list(
            StoreDataset._shuffle(
                _Reader(),
                shuffle=True,
                seed=0,
                epoch=0,
                num_replicas=1,
                rank=0,
            )
        )

    assert groups == [[0]]
    stream.assert_called_once_with(
        tmp_path,
        10_000,
        (_VIEW,),
        prefix=None,
    )


@pytest.mark.parametrize("shuffle", (False, True))
def test_store_shuffle_zero_prefix_skips_payload_and_manifest_reads(
    tmp_path: Path,
    shuffle: bool,
) -> None:
    class _Samples:
        def __len__(self) -> int:
            return 10_000

    class _Reader:
        root = tmp_path
        samples = _Samples()
        views = (_VIEW,)

        def _reader_lock_for_current_process(self):
            return nullcontext()

        def _ensure_open(self) -> None:
            return None

    # Any of these calls would either inspect the sidecar or start reading a
    # manifest.  A zero planning prefix should finish before all of them.
    forbidden = (
        mock.patch.object(
            reader_module,
            "payload_groups_sidecar_is_large",
            side_effect=AssertionError("zero prefix touched payload sidecar"),
        ),
        mock.patch.object(
            reader_module,
            "payload_groups",
            side_effect=AssertionError("zero prefix loaded payload groups"),
        ),
        mock.patch.object(
            reader_module,
            "iter_sequential_payload_groups",
            side_effect=AssertionError("zero prefix read manifests"),
        ),
    )
    with shuffle_prefix(0):
        with forbidden[0], forbidden[1], forbidden[2]:
            iterator = StoreDataset._shuffle(
                _Reader(),
                shuffle=shuffle,
                seed=0,
                epoch=0,
                num_replicas=1,
                rank=0,
            )
            with pytest.raises(StopIteration):
                next(iterator)
