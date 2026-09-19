from __future__ import annotations

import os
import hashlib
import logging
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

from ..._runtime.sharding import iter_map_style_shard
from ...types import Spec
from ..._validation import positive_int


class HuggingFaceSource:
    def prepare(self, spec: Spec, cache_path: Path) -> Any:
        return _prepare_hf(spec, cache_path)

    def prepare_scoped(
        self, spec: Spec, cache_path: Path, *, max_bytes: int | None
    ) -> Any:
        return _prepare_scoped(spec, cache_path, max_bytes=max_bytes)

    def iter_shard(
        self,
        dataset: Any,
        *,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, Any]]:
        if isinstance(dataset, _StreamingHuggingFaceDataset):
            yield from dataset.iter_shard(num_shards=num_shards, shard_id=shard_id)
            return
        yield from iter_map_style_shard(dataset, num_shards, shard_id)


class HuggingFaceDiskSource:
    def prepare(self, spec: Spec, cache_path: Path) -> Any:
        _ = cache_path
        return self.open(spec)

    def open(self, spec: Spec) -> Any:
        return _prepare_hf_disk(spec)

    def iter_shard(
        self,
        dataset: Any,
        *,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, Any]]:
        yield from iter_map_style_shard(dataset, num_shards, shard_id)


def _prepare_hf(spec: Spec, cache_path: Path) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "HuggingFace datasets support requires `pip install anydataset[huggingface]`."
        ) from exc

    if spec.split is None:
        raise ValueError("huggingface source requires Spec.split.")
    # Specs freeze nested mappings for immutability. Hugging Face Datasets
    # distinguishes a plain dict from other Mapping implementations when it
    # sanitizes ``data_files``; thaw the options before crossing that boundary.
    load_kwargs = _load_kwargs(spec.load_options)
    decode_audio = load_kwargs.pop("decode_audio", True)
    if type(decode_audio) is not bool:
        raise TypeError("decode_audio must be a boolean")
    if "data_files" in load_kwargs:
        load_kwargs["data_files"] = _normalize_data_files(load_kwargs["data_files"])
    streaming = load_kwargs.pop("streaming", False)
    if type(streaming) is not bool:
        raise TypeError("Hugging Face streaming must be a boolean.")
    config_name = load_kwargs.pop("config_name", None)
    if config_name is not None:
        if "name" in load_kwargs:
            raise ValueError("Use either `config_name` or `name`, not both.")
        load_kwargs["name"] = config_name
    dataset_kwargs: dict[str, Any] = {
        "split": spec.split,
        **load_kwargs,
    }
    # Keep the third-party cache inside AnyDataset's physical source identity.
    dataset_kwargs["cache_dir"] = str(cache_path)
    if streaming:
        dataset_kwargs["streaming"] = True
        return _StreamingHuggingFaceDataset(
            _audio_decoding(load_dataset(spec.path, **dataset_kwargs), decode_audio)
        )
    return _audio_decoding(load_dataset(spec.path, **dataset_kwargs), decode_audio)


def _audio_decoding(rows: Any, enabled: bool) -> Any:
    if enabled:
        return rows
    from datasets import Audio

    # Physical formatting only: the preset owns field interpretation and decode.
    for name, feature in rows.features.items():
        if isinstance(feature, Audio):
            rows = rows.cast_column(name, replace(feature, decode=False))
    return rows


@dataclass
class _StreamingHuggingFaceDataset:
    """Replayable sharding facade for one Hugging Face streaming split."""

    dataset: Any

    def __iter__(self) -> Iterator[Any]:
        yield from self.dataset

    def iter_shard(
        self,
        *,
        num_shards: int,
        shard_id: int,
    ) -> Iterator[tuple[int, Any]]:
        if num_shards <= 0 or shard_id < 0 or shard_id >= num_shards:
            raise ValueError("invalid streaming shard")
        shard = self.dataset
        shard_fn = getattr(shard, "shard", None)
        if num_shards > 1:
            if not callable(shard_fn):
                raise RuntimeError(
                    "Hugging Face streaming dataset does not provide native sharding."
                )
            # ``IterableDataset.shard`` defaults to contiguous partitioning.
            # Use modulo ownership so the local position reconstructs the
            # stable source-global index expected by AnyDataset's identity and
            # cost scopes, without scanning preceding contiguous shards.
            shard = shard_fn(num_shards, shard_id, contiguous=False)
        for local_index, row in enumerate(cast(Iterable[Any], shard)):
            # IterableDataset.shard uses modulo ownership by default, so this
            # reconstructs the stable global index used by downstream identity
            # and cost scopes without materializing the stream.
            yield shard_id + local_index * num_shards, row


def _normalize_data_files(value: Any) -> Any:
    """Use plain dict/list containers accepted by datasets' pattern sanitizer."""

    if isinstance(value, Mapping):
        return {key: _normalize_data_files(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalize_data_files(child) for child in value]
    return value


_PINNED_HUB_FILE = re.compile(r"^hf://datasets/[\w.-]+/[\w.-]+@[0-9a-f]{40}/[\w./-]+$")


def _scoped_files(spec: Spec) -> tuple[str, ...]:
    # Only packaged WebDataset over explicit files has a verified no-external-
    # writes contract here. Hub builders and caller DownloadConfig/storage
    # overrides could write to caches outside the lease.
    if spec.path != "webdataset" or spec.split is None:
        raise ValueError(
            "scoped HF preparation requires webdataset and an explicit split"
        )
    allowed = {
        "data_files",
        "revision",
        "streaming",
        "writer_batch_size",
        "decode_audio",
    }
    extra = set(spec.load_options) - allowed
    if extra:
        raise ValueError(f"unsupported scoped HF option: {min(extra)}")
    if spec.load_options.get("streaming", False) is not False:
        raise ValueError("scoped HF preparation requires map-style data, not streaming")
    if type(spec.load_options.get("decode_audio", True)) is not bool:
        raise TypeError("decode_audio must be a boolean")
    revision = spec.load_options.get("revision")
    if revision is not None and (
        not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None
    ):
        raise ValueError("scoped HF revision must be an exact commit")
    selected = spec.load_options.get("data_files")
    if isinstance(selected, Mapping):
        if set(selected) != {spec.split}:
            raise ValueError(
                "scoped HF data_files must contain only the selected split"
            )
        selected = selected[spec.split]
    if isinstance(selected, str):
        selected = (selected,)
    if not isinstance(selected, (list, tuple)) or not selected:
        raise ValueError("scoped HF requires a nonempty explicit data_files list")
    files: list[str] = []
    for value in selected:
        if not isinstance(value, str) or any(char in value for char in "*?[]"):
            raise ValueError("scoped HF data_files must be exact files, not patterns")
        if value.startswith("hf://"):
            if not _PINNED_HUB_FILE.fullmatch(value) or ".." in value.split("/"):
                raise ValueError("scoped HF files require an exact pinned Hub URL")
            if revision is not None and f"@{revision}/" not in value:
                raise ValueError("scoped HF file revision differs from Spec revision")
        elif (
            "://" in value or not Path(value).is_absolute() or not Path(value).is_file()
        ):
            raise ValueError(
                "scoped HF files must be pinned Hub URLs or existing absolute files"
            )
        if value in files:
            raise ValueError("scoped HF data_files must not contain duplicate files")
        files.append(value)
    return tuple(files)


def _prepare_scoped(
    spec: Spec, cache_path: Path, *, max_bytes: int | None
) -> _ScopedHuggingFaceRows:
    files = _scoped_files(spec)
    from datasets import DownloadConfig, load_dataset
    from huggingface_hub import HfFileSystem

    filesystem = None
    sizes: list[int] = []
    hashes: list[str | None] = []
    for original in files:
        if original.startswith("hf://"):
            if filesystem is None:
                filesystem = HfFileSystem(skip_instance_cache=True)
            info = filesystem.info(original)
            sizes.append(positive_int("Hub file size", info["size"]))
            lfs = info.get("lfs")
            hashes.append(lfs.get("sha256") if isinstance(lfs, Mapping) else None)
        else:
            sizes.append(positive_int("file size", Path(original).stat().st_size))
            hashes.append(None)
    if max_bytes is not None and sum(sizes) > max_bytes:
        raise ValueError("scoped downloads exceed preparation budget before decoding")

    cache_path.mkdir(parents=True, exist_ok=False)
    originals: dict[str, str] = {}
    for index, (original, size, expected_hash) in enumerate(
        zip(files, sizes, hashes, strict=True)
    ):
        target = cache_path / "inputs" / str(index) / Path(original).name
        target.parent.mkdir(parents=True, exist_ok=True)
        if original.startswith("hf://"):
            assert filesystem is not None
            # This is a byte download, not an iterable dataset. The official
            # HTTP stream uses no persistent Hub/XET cache and owns retries.
            with filesystem.open(
                original, "rb", block_size=0, cache_type="none"
            ) as source:
                with target.open("xb") as output:
                    digest = _copy_scoped(source, output, size)
        else:
            with Path(original).open("rb") as source, target.open("xb") as output:
                digest = _copy_scoped(source, output, size)
        if expected_hash is not None and digest != expected_hash:
            raise ValueError(
                "scoped Hub download content hash differs from LFS metadata"
            )
        logging.getLogger(__name__).info(
            "scoped HF download ready: spec=%s file=%d bytes=%d sha256=%s",
            spec.id,
            index,
            size,
            digest,
        )
        originals[str(target)] = original

    options = {
        key: _plain_value(spec.load_options[key])
        for key in ("writer_batch_size",)
        if key in spec.load_options
    }
    selected_split = cast(str, spec.split)
    rows = load_dataset(
        "webdataset",
        split=selected_split,
        data_files={selected_split: list(originals)},
        cache_dir=str(cache_path / "arrow"),
        download_config=DownloadConfig(cache_dir=str(cache_path / "downloads")),
        **options,
    )
    return _ScopedHuggingFaceRows(
        _audio_decoding(rows, spec.load_options.get("decode_audio", True)), originals
    )


def _copy_scoped(source: Any, output: Any, expected_size: int) -> str:
    digest = hashlib.sha256()
    copied = 0
    while block := source.read(1024 * 1024):
        copied += len(block)
        if copied > expected_size:
            raise ValueError("scoped download exceeds its declared size")
        output.write(block)
        digest.update(block)
    if copied != expected_size:
        raise ValueError("scoped download is truncated")
    return digest.hexdigest()


class _ScopedHuggingFaceRows:
    """Release Arrow ownership and preserve URL provenance after local staging."""

    def __init__(self, rows: Any, originals: Mapping[str, str]) -> None:
        self._rows = rows
        self._originals = originals
        self._pid = os.getpid()

    def _open_rows(self) -> Any:
        if self._pid != os.getpid():
            raise RuntimeError("scoped rows cannot cross process boundaries")
        if self._rows is None:
            raise RuntimeError("scoped rows are closed")
        return self._rows

    def __len__(self) -> int:
        return len(self._open_rows())

    def __getitem__(self, index: int) -> Any:
        row = dict(self._open_rows()[index])
        row["__url__"] = self._originals[row["__url__"]]
        return row

    def __iter__(self) -> Iterator[Any]:
        for index in range(len(self)):
            yield self[index]

    def close(self) -> None:
        if self._pid != os.getpid():
            raise RuntimeError("scoped rows cannot cross process boundaries")
        self._rows = None

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError("scoped rows cannot be pickled or sent to workers")


def _prepare_hf_disk(spec: Spec) -> Any:
    try:
        from datasets import DatasetDict, load_from_disk
    except ImportError as exc:
        raise ImportError(
            "HuggingFace datasets support requires `pip install anydataset[huggingface]`."
        ) from exc

    dataset = load_from_disk(spec.path, **_load_kwargs(spec.load_options))
    if not isinstance(dataset, DatasetDict):
        if spec.split is not None:
            raise ValueError(
                "huggingface_disk split is only supported for DatasetDict inputs."
            )
        return dataset

    if spec.split is None:
        raise ValueError("huggingface_disk DatasetDict specs must set split.")
    if spec.split not in dataset:
        raise KeyError(f"HuggingFace disk dataset is missing split {spec.split!r}.")
    return dataset[spec.split]


def _load_kwargs(options: Mapping[str, Any]) -> dict[str, Any]:
    return {key: _plain_value(value) for key, value in options.items()}


def _plain_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_value(child) for key, child in value.items()}
    if isinstance(value, tuple):
        return tuple(_plain_value(child) for child in value)
    if isinstance(value, frozenset):
        return frozenset(_plain_value(child) for child in value)
    return value
