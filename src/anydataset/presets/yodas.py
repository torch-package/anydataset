from __future__ import annotations

import re
import os
import hashlib
import struct
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from typing import Any, Literal, cast
from urllib.parse import quote

import torch

from ..dataset.abc import AnyDataset
from ..permissions import WritePermissions
from ..types import Modality, Role, Source, Spec
from ..types.item import Transforms
from ._speech import (
    audio_item,
    reject_options,
    repository as _repository,
    revision as _revision,
    split as _split,
)


_DATASET = "YODAS"
_DEFAULT_REPOSITORY = "espnet/yodas"
_SPLITS = frozenset({"train"})
_CAPTIONS = frozenset({"all", "manual", "automatic"})
_LANGUAGE_PATTERN = re.compile(r"^[a-z]{2,3}$")
_SHARD_PATTERN = re.compile(r"^[a-z]{2,3}[0-9]{3}$")
_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
_ARCHIVE_PATTERN = re.compile(r"^[a-z]{2,3}[01][0-9]{2}/[0-9]{8}$")
_ARCHIVE_FILE_PATTERN = re.compile(
    r"^data/(?P<subset>[a-z]{2,3}[01][0-9]{2})/"
    r"(?P<kind>audio|duration|text)/(?P<name>[0-9]{8})"
    r"(?P<suffix>\.tar\.gz|\.txt)$"
)

Caption = Literal["all", "manual", "automatic"]
ArchiveCaption = Literal["manual", "automatic"]
Subset = str | Sequence[str]


@dataclass(frozen=True)
class YODASArchive:
    """One immutable YODAS audio archive and its metadata sidecars."""

    archive_id: str
    subset: str
    language: str
    caption: ArchiveCaption
    audio_path: str
    duration_path: str
    text_path: str | None


@dataclass(frozen=True)
class YODASCatalog:
    """A repository snapshot resolved to one exact Hub commit."""

    repository: str
    requested_revision: str
    resolved_revision: str
    license: str
    archives: tuple[YODASArchive, ...]


class EmptyAudio(ValueError):
    """Proven zero-data PCM member; policy/audit remain the consumer's responsibility.

    All other decode/container failures use their normal exceptions. Catch this
    type explicitly, never infer emptiness from a decoder error message.
    """

    reason = "empty_pcm_v1"

    def __init__(
        self, *, archive: str, key: str, sha256: str, evidence: dict[str, int]
    ) -> None:
        self.archive, self.key, self.sha256 = archive, key, sha256
        self.evidence = evidence
        super().__init__(f"YODAS empty PCM: archive={archive!r} key={key!r}")


class YODAS(AnyDataset):
    """Map YODAS WebDataset audio shards to canonical audio samples.

    YODAS contains about 369,510 hours across 149 languages.  The public
    repository stores WebDataset audio archives under ``data/<subset>/audio``;
    this preset uses the generic ``webdataset`` builder rather than the
    deprecated YODAS loading script.  It intentionally exposes audio only:
    acoustic pretraining does not require captions, while CTC callers should
    join the separately published text sidecars with an explicit inventory.

    ``subset`` may be ``"all"``, ``"manual"``, ``"automatic"``, one explicit
    shard such as ``"en000"``, or a sequence of explicit shard names.  Use
    ``language``/``languages`` with ``caption`` to select all matching shards
    without enumerating the inventory in application code.

    ``archive="en000/00000000"`` selects exactly one file at an immutable
    40-character commit, without catalog discovery. It cannot be combined with
    other selectors. Existence is checked by the physical source on prepare,
    not by this lazy constructor. HF preparation caches remain source-owned;
    selecting one archive does not impose a byte quota on those caches.
    """

    def __init__(
        self,
        split: str | None = None,
        *,
        language: str | None = None,
        languages: Sequence[str] | None = None,
        subset: Subset = "all",
        caption: Caption = "all",
        archive: str | None = None,
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        transforms: Transforms | None = None,
        cache_permissions: WritePermissions | None = None,
        **load_options: Any,
    ) -> None:
        super().__init__(
            spec=create_spec(
                split=split,
                language=language,
                languages=languages,
                subset=subset,
                caption=caption,
                archive=archive,
                repository=repository,
                revision=revision,
                **load_options,
            ),
            parse_fn=partial(_parse_yodas_row, dataset=_DATASET),
            transforms=transforms,
            cache_permissions=cache_permissions,
        )

    @staticmethod
    def catalog(
        *,
        language: str | None = None,
        languages: Sequence[str] | None = None,
        subset: Subset = "all",
        caption: Caption = "all",
        repository: str = _DEFAULT_REPOSITORY,
        revision: str | None = None,
        expected_revision: str | None = None,
    ) -> YODASCatalog:
        """List archive/sidecar pairs without downloading audio payloads.

        The returned ``resolved_revision`` is always an exact 40-character
        commit SHA.  Passing ``expected_revision`` makes mutable Hub refs fail
        closed if they no longer resolve to the expected snapshot.  Passing an
        exact SHA as ``revision`` enables the same check automatically.
        """

        return _catalog(
            language=language,
            languages=languages,
            subset=subset,
            caption=caption,
            repository=repository,
            revision=revision,
            expected_revision=expected_revision,
        )


def create_spec(
    split: str | None = None,
    *,
    language: str | None = None,
    languages: Sequence[str] | None = None,
    subset: Subset = "all",
    caption: Caption = "all",
    archive: str | None = None,
    repository: str = _DEFAULT_REPOSITORY,
    revision: str | None = None,
    **load_options: Any,
) -> Spec:
    options = dict(load_options)
    reject_options(
        options, {"config_name", "name", "data_files", "decode_audio"}, _DATASET
    )
    options["decode_audio"] = False
    resolved_split = _split(split, default="train", dataset=_DATASET, valid=_SPLITS)
    resolved_caption = _caption(caption)
    patterns = _patterns(
        repository=_repository(repository, dataset=_DATASET),
        revision=None if revision is None else _revision(revision, dataset=_DATASET),
        language=language,
        languages=languages,
        subset=subset,
        caption=resolved_caption,
        archive=archive,
    )
    options["data_files"] = {resolved_split: patterns}
    if revision is not None:
        options["revision"] = _revision(revision, dataset=_DATASET)
    return Spec(
        source=Source.HF,
        path="webdataset",
        split=resolved_split,
        load_options=options,
    )


def _parse_yodas_row(row: Any, *, dataset: str) -> dict[tuple[Role, Modality], Any]:
    """Map a WebDataset row while retaining stable archive labels."""

    if not isinstance(row, Mapping):
        raise TypeError(f"{dataset} rows must be mappings.")
    stable_row = dict(row)
    if "__key__" in row:
        stable_row["yodas_key"] = row["__key__"]
    if "__url__" in row:
        archive = _archive_label(row["__url__"])
        if archive is not None:
            stable_row["yodas_archive"] = archive
    value = stable_row.get("wav")
    if (
        isinstance(value, Mapping)
        and "bytes" in value
        and not isinstance(value["bytes"], bytes)
    ):
        raise ValueError(
            "YODAS encoded WAV requires embedded bytes, not a path-only value"
        )
    if isinstance(value, Mapping) and isinstance(value.get("bytes"), bytes):
        payload = value["bytes"]
        pcm = _pcm_info(payload)
        info, data_offset = pcm if pcm is not None else (None, 0)
        digest = hashlib.sha256(payload).hexdigest()
        stable_row["yodas_sha256"] = digest
        if info is not None and info["frames"] == 0:
            archive, key = stable_row.get("yodas_archive"), stable_row.get("yodas_key")
            if not isinstance(archive, str) or not isinstance(key, str):
                raise ValueError("empty YODAS member requires archive and native key")
            raise EmptyAudio(archive=archive, key=key, sha256=digest, evidence=info)
        if (
            info is not None
            and info["bits_per_sample"] == 16
            and sys.byteorder == "little"
        ):
            # Only validated classic s16le PCM. Scaling by a power of two is
            # exact in float32; preserve interleaved channel order and all frames.
            buffer = bytearray(
                memoryview(payload)[data_offset : data_offset + info["data_bytes"]]
            )
            data = torch.frombuffer(buffer, dtype=torch.int16).to(torch.float32)
            data = data.reshape(-1, info["channels"]).T.contiguous().mul_(1 / 32768)
            sample_rate = info["sample_rate"]
        else:
            # Other formats still require the existing decoder; no error fallback.
            from torchcodec.decoders import AudioDecoder  # pyright: ignore[reportPrivateImportUsage]

            try:
                samples = AudioDecoder(payload).get_all_samples()
            except RuntimeError as error:
                raise RuntimeError(
                    f"YODAS audio decode failed: archive={stable_row.get('yodas_archive')!r} "
                    f"key={stable_row.get('yodas_key')!r}: {error}"
                ) from error
            data, sample_rate = samples.data, samples.sample_rate
        if info is not None and (
            data.shape[-1] != info["frames"]
            or sample_rate != info["sample_rate"]
            or data.shape[0] != info["channels"]
        ):
            raise ValueError("decoded PCM shape differs from validated container")
        stable_row["wav"] = {
            "array": data,
            "sampling_rate": sample_rate,
        }
    try:
        audio = audio_item(
            stable_row,
            dataset=dataset,
            audio_fields=("wav", "audio"),
            file_fields=("wav_path", "audio_path"),
            label_fields=("yodas_key", "yodas_archive", "yodas_sha256"),
        )
    except RuntimeError as error:
        raise RuntimeError(
            f"{dataset} audio decode failed: "
            f"archive={stable_row.get('yodas_archive')!r} "
            f"key={stable_row.get('yodas_key')!r}: {error}"
        ) from error
    return {(Role.DEFAULT, Modality.AUDIO): audio}


def _pcm_info(payload: bytes) -> tuple[dict[str, int], int] | None:
    """Validate RIFF boundaries; recognize only classic PCM for empty evidence."""
    if payload[:4] != b"RIFF":
        return None
    if (
        len(payload) < 12
        or payload[8:12] != b"WAVE"
        or struct.unpack_from("<I", payload, 4)[0] + 8 != len(payload)
    ):
        raise ValueError("invalid WAV RIFF length/header")
    offset = 12
    chunks = 0
    fmt: bytes | None = None
    data_bytes: int | None = None
    data_offset = 0
    while offset < len(payload):
        chunks += 1
        if offset + 8 > len(payload):
            raise ValueError("truncated WAV chunk header")
        kind = payload[offset : offset + 4]
        size = struct.unpack_from("<I", payload, offset + 4)[0]
        start = offset + 8
        offset = start + size + size % 2
        if offset > len(payload):
            raise ValueError("truncated WAV chunk payload")
        if kind == b"fmt ":
            if fmt is not None:
                raise ValueError("duplicate WAV format chunk")
            fmt = payload[start : start + size]
        elif kind == b"data":
            if data_bytes is not None:
                raise ValueError("duplicate WAV data chunk")
            data_bytes = size
            data_offset = start
    if fmt is None or len(fmt) < 16 or data_bytes is None:
        raise ValueError("WAV requires format and data chunks")
    tag, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", fmt)
    if tag != 1:
        return None
    if (
        channels <= 0
        or rate <= 0
        or bits not in {8, 16, 24, 32}
        or align != channels * (bits // 8)
        or byte_rate != rate * align
        or data_bytes % align
        or (len(fmt) != 16 and fmt[16:] != b"\0\0")
    ):
        raise ValueError("invalid PCM format or partial frame")
    if data_bytes == 0 and chunks != 2:
        raise ValueError("zero-data PCM with extra chunks is not proven empty")
    return {
        "frames": data_bytes // align,
        "data_bytes": data_bytes,
        "channels": channels,
        "sample_rate": rate,
        "bits_per_sample": bits,
        "file_bytes": len(payload),
    }, data_offset


def _archive_label(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    marker = "/data/"
    if marker in value:
        return f"data/{value.split(marker, 1)[1]}"
    if value.startswith("data/"):
        return value
    return value.rsplit("/", 1)[-1]


def _patterns(
    *,
    repository: str,
    revision: str | None,
    language: str | None,
    languages: Sequence[str] | None,
    subset: Subset,
    caption: Caption,
    archive: str | None,
) -> tuple[str, ...]:
    root = f"hf://datasets/{quote(repository, safe='/')}"
    if revision is not None:
        root += f"@{quote(revision, safe='')}"
    if archive is not None:
        if not isinstance(archive, str) or not _ARCHIVE_PATTERN.fullmatch(archive):
            raise ValueError(
                "YODAS archive must be a subset/eight-digit ID, e.g. en000/00000000."
            )
        if (
            language is not None
            or languages is not None
            or subset != "all"
            or caption != "all"
        ):
            raise ValueError(
                "YODAS archive cannot be combined with language, languages, subset or caption."
            )
        if revision is None or not _COMMIT_PATTERN.fullmatch(revision):
            raise ValueError(
                "YODAS archive requires an exact 40-character commit revision."
            )
        archive_subset, name = archive.split("/")
        return (f"{root}/data/{archive_subset}/audio/{name}.tar.gz",)

    selected_languages, explicit_subsets, resolved_caption = _selection(
        language=language,
        languages=languages,
        subset=subset,
        caption=caption,
    )
    if explicit_subsets is not None:
        selectors = explicit_subsets
    else:
        suffix = _caption_glob(resolved_caption)
        if selected_languages:
            selectors = tuple(f"{prefix}{suffix}" for prefix in selected_languages)
        else:
            selectors = (suffix if suffix == "*" else f"*{suffix}",)

    return tuple(f"{root}/data/{selector}/audio/*.tar.gz" for selector in selectors)


def _catalog(
    *,
    language: str | None,
    languages: Sequence[str] | None,
    subset: Subset,
    caption: Caption,
    repository: str,
    revision: str | None,
    expected_revision: str | None,
) -> YODASCatalog:
    selected_languages, explicit_subsets, resolved_caption = _selection(
        language=language,
        languages=languages,
        subset=subset,
        caption=caption,
    )
    resolved_repository = _repository(repository, dataset=_DATASET)
    requested_revision = (
        "main" if revision is None else _revision(revision, dataset=_DATASET)
    )
    expected = _expected_revision(expected_revision)
    if expected is None and _COMMIT_PATTERN.fullmatch(requested_revision):
        expected = requested_revision

    info = _repo_info(resolved_repository, requested_revision)
    resolved_revision = _resolved_revision(_attribute(info, "sha"))
    if expected is not None and resolved_revision != expected:
        raise RuntimeError(
            "YODAS repository revision drifted: "
            f"expected {expected}, resolved {resolved_revision}."
        )
    license_name = _license(_attribute(info, "card_data"))
    paths = _sibling_paths(_attribute(info, "siblings"))
    archives = tuple(
        archive
        for archive in _archives(paths)
        if _selected(
            archive,
            languages=selected_languages,
            subsets=explicit_subsets,
            caption=resolved_caption,
        )
    )
    if not archives:
        raise ValueError("YODAS catalog selection matched no archives.")
    return YODASCatalog(
        repository=resolved_repository,
        requested_revision=requested_revision,
        resolved_revision=resolved_revision,
        license=license_name,
        archives=archives,
    )


def _selection(
    *,
    language: str | None,
    languages: Sequence[str] | None,
    subset: Subset,
    caption: Caption,
) -> tuple[tuple[str, ...], tuple[str, ...] | None, Caption]:
    selected_languages = _languages(language, languages)
    resolved_caption = _caption(caption)
    subset_mode = _subset_mode(subset)
    if subset_mode != "all":
        if resolved_caption != "all" and resolved_caption != subset_mode:
            raise ValueError("YODAS subset and caption selections conflict.")
        resolved_caption = subset_mode
    explicit_subsets = _subsets(subset)
    if explicit_subsets is not None:
        if selected_languages:
            raise ValueError("YODAS subset selection conflicts with language(s).")
        if resolved_caption != "all":
            raise ValueError("YODAS explicit subset selection conflicts with caption.")
    return selected_languages, explicit_subsets, resolved_caption


def _repo_info(repository: str, revision: str) -> Any:
    try:
        hub = import_module("huggingface_hub")
    except ImportError as exc:
        raise ImportError(
            "YODAS catalog discovery requires 'pip install anydataset[huggingface]'."
        ) from exc
    api_type = getattr(hub, "HfApi", None)
    if api_type is None:
        raise ImportError("huggingface_hub does not expose HfApi.")
    endpoint = os.environ.get("HF_ENDPOINT")
    api = api_type() if endpoint is None else api_type(endpoint=endpoint)
    return api.dataset_info(
        repo_id=repository,
        revision=revision,
        files_metadata=False,
    )


def _attribute(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _resolved_revision(value: Any) -> str:
    if not isinstance(value, str) or _COMMIT_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "YODAS Hub metadata must contain an exact 40-character commit SHA."
        )
    return value


def _expected_revision(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or _COMMIT_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "YODAS expected_revision must be an exact 40-character commit SHA."
        )
    return value


def _license(card_data: Any) -> str:
    value = _attribute(card_data, "license")
    if not isinstance(value, str) or not value:
        raise ValueError("YODAS Hub metadata must contain a non-empty license.")
    return value


def _sibling_paths(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("YODAS Hub metadata must contain a sibling sequence.")
    paths: list[str] = []
    for sibling in value:
        path = _attribute(sibling, "rfilename")
        if not isinstance(path, str) or not path:
            raise ValueError("YODAS Hub siblings must contain non-empty filenames.")
        paths.append(path)
    if not paths:
        raise ValueError("YODAS Hub siblings must not be empty.")
    if len(set(paths)) != len(paths):
        raise ValueError("YODAS Hub siblings must contain unique filenames.")
    return tuple(paths)


def _archives(paths: Sequence[str]) -> tuple[YODASArchive, ...]:
    by_kind: dict[str, dict[tuple[str, str], str]] = {
        "audio": {},
        "duration": {},
        "text": {},
    }
    for path in paths:
        relevant = path.startswith("data/") and any(
            f"/{kind}/" in path for kind in by_kind
        )
        match = _ARCHIVE_FILE_PATTERN.fullmatch(path)
        if match is None:
            if relevant:
                raise ValueError(f"Unexpected YODAS archive-sidecar path: {path!r}.")
            continue
        kind = match.group("kind")
        suffix = match.group("suffix")
        expected_suffix = ".tar.gz" if kind == "audio" else ".txt"
        if suffix != expected_suffix:
            raise ValueError(f"Unexpected YODAS {kind} suffix: {path!r}.")
        key = (match.group("subset"), match.group("name"))
        if key in by_kind[kind]:
            raise ValueError(f"Duplicate YODAS {kind} archive key: {key!r}.")
        by_kind[kind][key] = path

    audio_keys = set(by_kind["audio"])
    duration_keys = set(by_kind["duration"])
    if not audio_keys:
        raise ValueError("YODAS catalog contains no audio archives.")
    if audio_keys != duration_keys:
        missing = sorted(audio_keys - duration_keys)
        orphan = sorted(duration_keys - audio_keys)
        raise ValueError(
            "YODAS audio/duration sidecars are not one-to-one: "
            f"missing_duration={missing[:1]!r}, orphan_duration={orphan[:1]!r}."
        )
    orphan_text = sorted(set(by_kind["text"]) - audio_keys)
    if orphan_text:
        raise ValueError(
            f"YODAS text sidecar has no audio archive: {orphan_text[0]!r}."
        )

    archives = []
    for subset_name, archive_name in sorted(audio_keys):
        caption_name = _archive_caption(subset_name)
        key = (subset_name, archive_name)
        archives.append(
            YODASArchive(
                archive_id=f"{subset_name}/{archive_name}",
                subset=subset_name,
                language=subset_name[:-3],
                caption=caption_name,
                audio_path=by_kind["audio"][key],
                duration_path=by_kind["duration"][key],
                text_path=by_kind["text"].get(key),
            )
        )
    return tuple(archives)


def _archive_caption(subset: str) -> ArchiveCaption:
    if subset[-3] == "0":
        return "manual"
    if subset[-3] == "1":
        return "automatic"
    raise ValueError(f"Unsupported YODAS caption tier: {subset!r}.")


def _selected(
    archive: YODASArchive,
    *,
    languages: tuple[str, ...],
    subsets: tuple[str, ...] | None,
    caption: Caption,
) -> bool:
    if subsets is not None:
        return archive.subset in subsets
    if languages and archive.language not in languages:
        return False
    return caption == "all" or archive.caption == cast(ArchiveCaption, caption)


def _subset_mode(value: Subset) -> Caption:
    if not isinstance(value, str):
        return "all"
    normalized = value.strip().lower()
    if normalized not in _CAPTIONS:
        return "all"
    return normalized  # type: ignore[return-value]


def _languages(
    language: str | None,
    languages: Sequence[str] | None,
) -> tuple[str, ...]:
    if language is not None and languages is not None:
        raise ValueError("YODAS accepts either language or languages, not both.")
    selected: Sequence[str] | None
    if language is not None:
        selected = (language,)
    else:
        selected = languages
    if selected is None:
        return ()
    if isinstance(selected, (str, bytes)):
        raise TypeError("YODAS languages must be a language or sequence of languages.")
    resolved: list[str] = []
    for value in selected:
        if not isinstance(value, str) or not _LANGUAGE_PATTERN.fullmatch(value):
            raise ValueError(
                "YODAS language must contain two or three lowercase letters."
            )
        if value in resolved:
            raise ValueError(f"Duplicate YODAS language: {value!r}.")
        resolved.append(value)
    if not resolved:
        raise ValueError("YODAS languages must not be empty.")
    return tuple(resolved)


def _subsets(value: Subset) -> tuple[str, ...] | None:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"all", "manual", "automatic"}:
            return None
        values: Sequence[str] = (normalized,)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, str)):
        values = value
    else:
        raise TypeError("YODAS subset must be a name or sequence of names.")
    resolved: list[str] = []
    for item in values:
        if not isinstance(item, str) or not _SHARD_PATTERN.fullmatch(item):
            raise ValueError("YODAS subset names must match <language><three digits>.")
        if item in resolved:
            raise ValueError(f"Duplicate YODAS subset: {item!r}.")
        resolved.append(item)
    if not resolved:
        raise ValueError("YODAS subset sequence must not be empty.")
    return tuple(resolved)


def _caption(value: str) -> Caption:
    if not isinstance(value, str):
        raise TypeError("YODAS caption must be a string.")
    normalized = value.strip().lower()
    if normalized not in _CAPTIONS:
        choices = ", ".join(sorted(_CAPTIONS))
        raise ValueError(f"YODAS caption must be one of: {choices}.")
    return normalized  # type: ignore[return-value]


def _caption_glob(caption: Caption) -> str:
    if caption == "all":
        return "*"
    return "0??" if caption == "manual" else "1??"


__all__ = ["YODAS", "YODASArchive", "YODASCatalog"]
