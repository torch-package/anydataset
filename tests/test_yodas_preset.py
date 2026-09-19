from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest

from anydataset import AnyDataset, Preset, Source
from anydataset.presets import YODAS, YODASArchive, YODASCatalog
from anydataset.types import AudioItem, AudioMeta, AudioView, Modality, Role, Sample


def _waveform() -> dict[str, Any]:
    return {"array": [0.0, 0.25], "sampling_rate": 16_000}


def _audio(sample: Sample) -> AudioItem:
    return cast(AudioItem, sample[Role.DEFAULT, Modality.AUDIO])


_REVISION = "a" * 40


def _repository_info(
    *paths: str,
    revision: str = _REVISION,
    license_name: str = "cc-by-3.0",
) -> SimpleNamespace:
    return SimpleNamespace(
        sha=revision,
        card_data=SimpleNamespace(license=license_name),
        siblings=tuple(SimpleNamespace(rfilename=path) for path in paths),
    )


def _catalog_paths() -> tuple[str, ...]:
    return (
        "README.md",
        "data/en100/duration/00000002.txt",
        "data/de000/audio/00000001.tar.gz",
        "data/en000/text/00000000.txt",
        "data/en100/audio/00000002.tar.gz",
        "data/en000/audio/00000000.tar.gz",
        "data/de000/duration/00000001.txt",
        "data/en000/duration/00000000.txt",
    )


def test_default_spec_selects_all_yodas_audio_shards() -> None:
    spec = Preset.YODAS.spec(revision="revision-1")

    assert spec.source is Source.HF
    assert spec.path == "webdataset"
    assert spec.split == "train"
    assert spec.load_options == {
        "decode_audio": False,
        "data_files": {
            "train": ("hf://datasets/espnet/yodas@revision-1/data/*/audio/*.tar.gz",)
        },
        "revision": "revision-1",
    }


def test_exact_archive_is_lazy_and_selects_only_one_immutable_audio_file() -> None:
    with mock.patch("anydataset.presets.yodas._repo_info") as discovery:
        dataset = YODAS(archive="ar000/00000000", revision=_REVISION)
        spec = Preset.YODAS.spec(archive="ar000/00000000", revision=_REVISION)
    discovery.assert_not_called()
    assert dataset.spec == spec
    assert spec.load_options["data_files"] == {
        "train": (
            f"hf://datasets/espnet/yodas@{_REVISION}/data/ar000/audio/00000000.tar.gz",
        )
    }
    assert spec.id != Preset.YODAS.spec(archive="ar000/00000001", revision=_REVISION).id
    assert spec.id != Preset.YODAS.spec(archive="ar000/00000000", revision="b" * 40).id


def test_exact_archive_prepare_passes_only_selected_audio_to_hf(tmp_path: Any) -> None:
    from anydataset.dataset.source.huggingface import HuggingFaceSource

    dataset = YODAS(archive="en000/00000000", revision=_REVISION)
    fake_hf = types.ModuleType("datasets")
    load_dataset = mock.Mock(return_value=SimpleNamespace(features={}))
    from datasets import Audio

    fake_hf.Audio = Audio
    fake_hf.load_dataset = load_dataset  # type: ignore[attr-defined]
    with mock.patch.dict(sys.modules, {"datasets": fake_hf}):
        HuggingFaceSource().prepare(dataset.spec, tmp_path)
    load_dataset.assert_called_once_with(
        "webdataset",
        split="train",
        data_files={
            "train": [
                f"hf://datasets/espnet/yodas@{_REVISION}/data/en000/audio/00000000.tar.gz"
            ]
        },
        revision=_REVISION,
        cache_dir=str(tmp_path),
    )


@pytest.mark.parametrize(
    "archive",
    [
        "",
        "../00000000",
        "en200/00000000",
        "en000/*",
        "en000/1",
        "en000/00000000.tar.gz",
        "/en000/00000000",
        "en000/00000000/extra",
        1,
    ],
)
def test_invalid_archive_is_rejected(archive: Any) -> None:
    with pytest.raises(ValueError, match="archive must"):
        Preset.YODAS.spec(archive=archive, revision=_REVISION)


@pytest.mark.parametrize("revision", [None, "main", "v1", "a" * 39, "A" * 40])
def test_exact_archive_requires_immutable_revision(revision: str | None) -> None:
    with pytest.raises(ValueError, match="exact 40-character"):
        Preset.YODAS.spec(archive="en000/00000000", revision=revision)


@pytest.mark.parametrize(
    "selection",
    [
        {"language": "en"},
        {"languages": ()},
        {"languages": ("en",)},
        {"subset": "en000"},
        {"caption": "manual"},
    ],
)
def test_archive_rejects_other_selectors(selection: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="cannot be combined"):
        Preset.YODAS.spec(archive="en000/00000000", revision=_REVISION, **selection)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"language": "en", "caption": "manual"},
            ("hf://datasets/espnet/yodas/data/en0??/audio/*.tar.gz",),
        ),
        (
            {"languages": ("en", "zh"), "caption": "automatic"},
            (
                "hf://datasets/espnet/yodas/data/en1??/audio/*.tar.gz",
                "hf://datasets/espnet/yodas/data/zh1??/audio/*.tar.gz",
            ),
        ),
        (
            {"subset": ("en000", "de000")},
            (
                "hf://datasets/espnet/yodas/data/en000/audio/*.tar.gz",
                "hf://datasets/espnet/yodas/data/de000/audio/*.tar.gz",
            ),
        ),
        (
            {"subset": "manual"},
            ("hf://datasets/espnet/yodas/data/*0??/audio/*.tar.gz",),
        ),
    ],
)
def test_spec_builds_deterministic_shard_patterns(
    kwargs: dict[str, Any], expected: tuple[str, ...]
) -> None:
    spec = Preset.YODAS.spec(**kwargs)

    assert spec.load_options["data_files"] == {"train": expected}


def test_yodas_rows_are_audio_only_and_keep_archive_labels() -> None:
    dataset = YODAS()
    dataset._dataset = [
        {
            "wav": _waveform(),
            "__key__": "./00000000/utt-00000",
            "__url__": "data/en000/audio/00000000.tar.gz",
        }
    ]

    sample = dataset[0]
    assert set(sample) == {(Role.DEFAULT, Modality.AUDIO)}
    audio = _audio(sample)
    assert audio.views == {AudioView.WAVEFORM: ([0.0, 0.25], 16_000)}
    assert audio.meta[AudioMeta.DURATION] == pytest.approx(2 / 16_000)
    assert audio.meta[AudioMeta.LABELS] == {
        "yodas_key": "./00000000/utt-00000",
        "yodas_archive": "data/en000/audio/00000000.tar.gz",
    }


def test_yodas_is_map_style_and_registered() -> None:
    dataset = AnyDataset.preset(Preset.YODAS)

    assert isinstance(dataset, YODAS)
    assert isinstance(dataset, AnyDataset)


def test_decoder_failure_reports_archive_and_member_without_skipping() -> None:
    dataset = YODAS()
    dataset._dataset = [
        {
            "wav": _waveform(),
            "__key__": "member",
            "__url__": "data/en000/audio/00000000.tar.gz",
        }
    ]
    failure = RuntimeError("No audio frames were decoded")
    with mock.patch("anydataset.presets.yodas.audio_item", side_effect=failure):
        with pytest.raises(
            RuntimeError, match="archive=.*en000.*key='member'"
        ) as caught:
            dataset[0]
    assert caught.value.__cause__ is failure


@pytest.mark.parametrize(
    "kwargs",
    [
        {"language": "EN"},
        {"language": "e"},
        {"languages": ()},
        {"languages": ("en", "en")},
        {"language": "en", "languages": ("de",)},
        {"subset": "en00"},
        {"subset": ("en000", "en000")},
        {"subset": ("en000",), "caption": "manual"},
        {"subset": ("en000",), "language": "en"},
        {"caption": "unknown"},
    ],
)
def test_yodas_rejects_ambiguous_or_invalid_selection(kwargs: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        Preset.YODAS.spec(**kwargs)


def test_yodas_rejects_reserved_loader_options() -> None:
    with pytest.raises(ValueError, match="reserve data_files"):
        Preset.YODAS.spec(data_files={"train": "other.tar"})


def test_catalog_pairs_sidecars_and_resolves_exact_revision() -> None:
    with mock.patch(
        "anydataset.presets.yodas._repo_info",
        return_value=_repository_info(*_catalog_paths()),
    ) as repo_info:
        catalog = YODAS.catalog(revision="main")

    assert isinstance(catalog, YODASCatalog)
    assert catalog.repository == "espnet/yodas"
    assert catalog.requested_revision == "main"
    assert catalog.resolved_revision == _REVISION
    assert catalog.license == "cc-by-3.0"
    assert tuple(archive.archive_id for archive in catalog.archives) == (
        "de000/00000001",
        "en000/00000000",
        "en100/00000002",
    )
    assert catalog.archives == (
        YODASArchive(
            archive_id="de000/00000001",
            subset="de000",
            language="de",
            caption="manual",
            audio_path="data/de000/audio/00000001.tar.gz",
            duration_path="data/de000/duration/00000001.txt",
            text_path=None,
        ),
        YODASArchive(
            archive_id="en000/00000000",
            subset="en000",
            language="en",
            caption="manual",
            audio_path="data/en000/audio/00000000.tar.gz",
            duration_path="data/en000/duration/00000000.txt",
            text_path="data/en000/text/00000000.txt",
        ),
        YODASArchive(
            archive_id="en100/00000002",
            subset="en100",
            language="en",
            caption="automatic",
            audio_path="data/en100/audio/00000002.tar.gz",
            duration_path="data/en100/duration/00000002.txt",
            text_path=None,
        ),
    )
    repo_info.assert_called_once_with("espnet/yodas", "main")


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"language": "en", "caption": "manual"}, ("en000/00000000",)),
        (
            {"languages": ("de", "en"), "caption": "manual"},
            (
                "de000/00000001",
                "en000/00000000",
            ),
        ),
        ({"subset": "automatic"}, ("en100/00000002",)),
        ({"subset": ("en100",)}, ("en100/00000002",)),
    ],
)
def test_catalog_uses_preset_selection_semantics(
    kwargs: dict[str, Any], expected: tuple[str, ...]
) -> None:
    with mock.patch(
        "anydataset.presets.yodas._repo_info",
        return_value=_repository_info(*_catalog_paths()),
    ):
        catalog = YODAS.catalog(**kwargs)

    assert tuple(archive.archive_id for archive in catalog.archives) == expected


@pytest.mark.parametrize("revision", ["b" * 40, "main"])
def test_catalog_fails_closed_on_revision_drift(revision: str) -> None:
    kwargs: dict[str, Any] = (
        {"revision": revision}
        if revision != "main"
        else {"revision": revision, "expected_revision": "b" * 40}
    )
    with (
        mock.patch(
            "anydataset.presets.yodas._repo_info",
            return_value=_repository_info(*_catalog_paths()),
        ),
        pytest.raises(RuntimeError, match="revision drifted"),
    ):
        YODAS.catalog(**kwargs)


@pytest.mark.parametrize(
    ("paths", "message"),
    [
        (("data/en000/audio/00000000.tar.gz",), "not one-to-one"),
        (
            (
                "data/en000/audio/00000000.tar.gz",
                "data/en000/duration/00000000.txt",
                "data/en000/text/00000001.txt",
            ),
            "text sidecar has no audio",
        ),
        (
            (
                "data/en000/audio/not-an-archive.tar.gz",
                "data/en000/duration/00000000.txt",
            ),
            "Unexpected YODAS archive-sidecar path",
        ),
    ],
)
def test_catalog_rejects_incomplete_or_malformed_pairings(
    paths: tuple[str, ...], message: str
) -> None:
    with (
        mock.patch(
            "anydataset.presets.yodas._repo_info",
            return_value=_repository_info(*paths),
        ),
        pytest.raises(ValueError, match=message),
    ):
        YODAS.catalog()


def test_catalog_uses_hub_repo_info_without_downloading_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    fake_hub = cast(Any, types.ModuleType("huggingface_hub"))

    class FakeApi:
        def __init__(self, **kwargs: Any) -> None:
            calls.append(("init", kwargs))

        def dataset_info(self, **kwargs: Any) -> SimpleNamespace:
            calls.append(("dataset_info", kwargs))
            return _repository_info(*_catalog_paths())

    fake_hub.HfApi = FakeApi
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example")
    with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
        catalog = YODAS.catalog(revision="main")

    assert catalog.resolved_revision == _REVISION
    assert calls == [
        ("init", {"endpoint": "https://hf-mirror.example"}),
        (
            "dataset_info",
            {
                "repo_id": "espnet/yodas",
                "revision": "main",
                "files_metadata": False,
            },
        ),
    ]
