from __future__ import annotations

import os
import pickle
import tarfile
import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from io import BytesIO
from itertools import zip_longest
from pathlib import Path
from typing import Any, BinaryIO, Callable, cast

import torch

from ..._io.files import StatFingerprint as _StatFingerprint
from ..._io.files import portable_stat_fingerprint as _portable_stat_fingerprint
from ..._io.files import stat_fingerprint as _stat_fingerprint
from ..._io.timing import measure
from ..._validation import validate_path_segment
from ...types.item import AudioView, FileBytes, Modality, Role, TextView, View
from ..jsonio import read_json, write_json
from ..manifest.schema import ViewManifestEntry
from ..paths import view_shard_index_path, view_shard_path

_DEFAULT_MAX_OPEN_SHARDS = 8
PAYLOAD_INDEX_VERSION = 1
# Missing or invalid offset sidecars must not turn the first payload read into
# an unbounded scan of a potentially dataset-sized tar shard.  Small legacy
# shards remain readable; larger shards require the explicit maintenance
# operation that rebuilds their sidecar.
_MAX_UNINDEXED_PAYLOAD_MEMBERS = 4096


@dataclass(frozen=True)
class Payload:
    key: str
    data: bytes


@dataclass
class _OpenArchive:
    archive: tarfile.TarFile
    members: dict[str, tarfile.TarInfo]
    fingerprint: _StatFingerprint
    members_complete: bool = True
    verified_members: set[str] = field(default_factory=set)

    def close(self) -> None:
        self.archive.close()


class PayloadCache:
    def __init__(self, max_open_shards: int = _DEFAULT_MAX_OPEN_SHARDS) -> None:
        if not isinstance(max_open_shards, int) or isinstance(max_open_shards, bool):
            raise TypeError("max_open_shards must be an integer.")
        if max_open_shards <= 0:
            raise ValueError("max_open_shards must be positive.")
        self.max_open_shards = max_open_shards
        self._pid = os.getpid()
        self._archives: OrderedDict[Path, _OpenArchive] = OrderedDict()
        self._lock = threading.RLock()

    def read(
        self,
        root: str | Path,
        view: tuple[Role, Modality, View],
        entry: ViewManifestEntry,
    ) -> bytes:
        with self._payload_stream(root, view, entry) as payload:
            return payload.read()

    def read_value(
        self,
        root: str | Path,
        view: tuple[Role, Modality, View],
        entry: ViewManifestEntry,
        *,
        unsafe_pickle: bool = False,
    ) -> Any:
        """Deserialize one payload directly from its open tar member stream."""

        with self._payload_stream(root, view, entry) as payload:
            return payload_value(view, payload, unsafe_pickle=unsafe_pickle)

    def close(self) -> None:
        self._reset_after_fork()
        with self._lock:
            archives = tuple(self._archives.values())
            self._archives.clear()
        for archive in archives:
            archive.close()

    def __getstate__(self) -> dict[str, int]:
        return {"max_open_shards": self.max_open_shards}

    def __setstate__(self, state: dict[str, int]) -> None:
        self.__init__(state["max_open_shards"])

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _archive(self, path: Path) -> _OpenArchive:
        fingerprint = _stat_fingerprint(path.stat())
        cached = self._archives.get(path)
        if cached is not None:
            if cached.fingerprint == fingerprint:
                self._archives.move_to_end(path)
                return cached
            del self._archives[path]
            cached.close()

        archive = tarfile.open(path, "r")
        try:
            fileno = getattr(archive.fileobj, "fileno", None)
            if not callable(fileno):
                raise OSError(f"View shard has no file descriptor: {path}")
            opened_fingerprint = _stat_fingerprint(
                os.fstat(cast(Callable[[], int], fileno)())
            )
            if opened_fingerprint != _stat_fingerprint(path.stat()):
                raise ValueError(f"View shard changed while opening: {path}")
            opened = _OpenArchive(
                archive=archive,
                members={},
                fingerprint=opened_fingerprint,
                members_complete=False,
            )
            indexed = _read_payload_index(path, opened_fingerprint)
            if indexed is None:
                self._load_members(opened)
            else:
                opened.members = indexed
        except Exception:
            archive.close()
            raise
        self._archives[path] = opened
        self._evict()
        return opened

    @contextmanager
    def _payload_stream(
        self,
        root: str | Path,
        view: tuple[Role, Modality, View],
        entry: ViewManifestEntry,
    ) -> Iterator[BinaryIO]:
        shard_path = _payload_shard_path(root, view, entry)
        self._reset_after_fork()
        with self._lock:
            opened = self._archive(shard_path)
            member = opened.members.get(entry.key)
            if member is None and not opened.members_complete:
                # A sidecar is only a read optimization.  If it is incomplete
                # or stale, fall back to the archive's authoritative member
                # table rather than returning a false missing-payload error.
                self._load_members(opened)
                member = opened.members.get(entry.key)
            elif (
                member is not None
                and not opened.members_complete
                and entry.key not in opened.verified_members
            ):
                # Verify the indexed entry against its tar header before using
                # it.  This keeps a damaged sidecar from silently returning a
                # different member while retaining O(1) lookup for valid ones.
                if not _indexed_member_matches(opened.archive, member, entry.key):
                    self._load_members(opened)
                    member = opened.members.get(entry.key)
                else:
                    opened.verified_members.add(entry.key)
            if member is None:
                raise KeyError(
                    f"View shard {entry.shard!r} is missing payload {entry.key!r}."
                )
            payload = opened.archive.extractfile(member)
            if payload is None:
                raise KeyError(
                    f"View shard {entry.shard!r} is missing payload {entry.key!r}."
                )
            try:
                yield cast(BinaryIO, payload)
            finally:
                payload.close()

    @staticmethod
    def _load_members(opened: _OpenArchive) -> None:
        opened.members = _payload_members(opened.archive)
        opened.members_complete = True
        opened.verified_members.clear()

    def _evict(self) -> None:
        while len(self._archives) > self.max_open_shards:
            _path, opened = self._archives.popitem(last=False)
            opened.close()

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        archives = tuple(self._archives.values())
        self._archives = OrderedDict()
        self._lock = threading.RLock()
        self._pid = pid
        for archive in archives:
            archive.close()


def payload_for_view(
    view: tuple[Role, Modality, View],
    sample_index: int,
    value: Any,
) -> Payload:
    _, modality, key = view
    if modality is Modality.AUDIO and key == AudioView.FILE:
        return _file_payload(sample_index, value)
    if modality is Modality.AUDIO and key == AudioView.WAVEFORM:
        return _waveform_payload(sample_index, value)
    if modality is Modality.TEXT and key == TextView.TEXT:
        return _text_payload(sample_index, value)
    return _torch_payload(sample_index, value)


def payload_value(
    view: tuple[Role, Modality, View],
    data: bytes | BinaryIO,
    *,
    unsafe_pickle: bool = False,
) -> Any:
    _, modality, key = view
    if modality is Modality.AUDIO and key == AudioView.FILE:
        if isinstance(data, bytes):
            return data
        return data.read()
    if modality is Modality.TEXT and key == TextView.TEXT:
        raw = data if isinstance(data, bytes) else data.read()
        return raw.decode("utf-8")
    source = BytesIO(data) if isinstance(data, bytes) else data
    try:
        return torch.load(
            source,
            map_location="cpu",
            weights_only=not unsafe_pickle,
        )
    except pickle.UnpicklingError as exc:
        if unsafe_pickle:
            raise
        raise ValueError(
            "Store payload could not be loaded with safe tensor-only "
            "deserialization. If this store contains custom Python payload "
            "objects and comes from a trusted source, pass "
            "unsafe_pickle_payloads=True."
        ) from exc


def read_payload_bytes(
    root: str | Path,
    view: tuple[Role, Modality, View],
    entry: ViewManifestEntry,
    *,
    cache: PayloadCache | None = None,
) -> bytes:
    if cache is not None:
        return cache.read(root, view, entry)
    shard_path = _payload_shard_path(root, view, entry)
    with tarfile.open(shard_path, "r") as archive:
        member = _payload_members(archive).get(entry.key)
        if member is None:
            raise KeyError(
                f"View shard {entry.shard!r} is missing payload {entry.key!r}."
            )
        payload = archive.extractfile(member)
        if payload is None:
            raise KeyError(
                f"View shard {entry.shard!r} is missing payload {entry.key!r}."
            )
        data = payload.read()
    return data


def add_payload(archive: tarfile.TarFile, payload: Payload) -> None:
    _validate_payload_key(payload.key)
    info = _payload_info(payload)
    offset = archive.offset
    archive.addfile(info, BytesIO(payload.data))
    # TarFile retains a copy, but addfile does not populate its read offsets.
    # Deriving the data offset from the final position includes PAX/GNU headers.
    recorded = archive.getmembers()[-1]
    recorded.offset = offset
    recorded.offset_data = archive.offset - (
        (info.size + tarfile.BLOCKSIZE - 1) // tarfile.BLOCKSIZE * tarfile.BLOCKSIZE
    )


def payload_tar_span(archive: tarfile.TarFile, payload: Payload) -> int:
    """Return the exact tar bytes occupied by one payload before end padding."""

    _validate_payload_key(payload.key)
    info = _payload_info(payload)
    header_size = len(info.tobuf(archive.format, archive.encoding, archive.errors))
    data_size = (
        (len(payload.data) + tarfile.BLOCKSIZE - 1)
        // tarfile.BLOCKSIZE
        * tarfile.BLOCKSIZE
    )
    return header_size + data_size


def _payload_info(payload: Payload) -> tarfile.TarInfo:
    info = tarfile.TarInfo(payload.key)
    info.size = len(payload.data)
    info.mtime = 0
    return info


def write_payload_index(
    root: str | Path,
    view: tuple[Role, Modality, View],
    shard: str,
    *,
    written_members: Sequence[tarfile.TarInfo] | None = None,
) -> Path:
    """Write a seekable payload offset index for a completed tar shard.

    The index is deliberately treated as disposable metadata.  Its fingerprint
    is checked by readers and a missing or malformed index falls back to a
    bounded tar member scan, so small older stores remain readable without
    allowing a large legacy shard to block a normal payload read.

    Fresh uncompressed ViewWriter shards may supply their retained member list.
    This cross-checks disk headers and end padding while seeking past payloads;
    maintenance callers without those records retain the streaming scan.

    Network filesystems can refresh shard metadata (mtime/ctime) between the
    two stats that bracket one indexing pass without any logical write, so a
    fingerprint mismatch is retried once on the now-closed file; a shard that
    truly keeps changing — a concurrent writer — still fails on the retry.
    """

    index_path = _write_payload_index_once(root, view, shard, written_members)
    if index_path is not None:
        return index_path
    index_path = _write_payload_index_once(root, view, shard, written_members)
    if index_path is None:
        raise ValueError(
            f"View shard changed while indexing: {view_shard_path(root, view, shard)}"
        )
    return index_path


def _write_payload_index_once(
    root: str | Path,
    view: tuple[Role, Modality, View],
    shard: str,
    written_members: Sequence[tarfile.TarInfo] | None,
) -> Path | None:
    """Run one index pass, or return ``None`` when the shard stat changed."""

    path = view_shard_path(root, view, shard)
    stat = path.stat()
    fingerprint = _stat_fingerprint(stat)
    portable_fingerprint = _portable_stat_fingerprint(stat)
    members: dict[str, dict[str, int]] = {}
    mode = "r|" if written_members is None else "r:"
    span = "tar_scan" if written_members is None else "tar_headers"
    with measure(span), tarfile.open(path, mode) as archive:
        if written_members is None:
            source = iter(archive)
        else:
            source = _verified_written_members(archive, written_members, stat.st_size)
        for member in source:
            if not member.isfile():
                continue
            if member.name in members:
                raise ValueError(
                    f"View shard has duplicate payload key {member.name!r}."
                )
            _validate_payload_key(member.name)
            members[member.name] = {
                "offset": member.offset_data,
                "size": member.size,
            }
    if _stat_fingerprint(path.stat()) != fingerprint:
        return None
    index_path = view_shard_index_path(root, view, shard)
    write_json(
        index_path,
        {
            "version": PAYLOAD_INDEX_VERSION,
            "fingerprint": list(fingerprint),
            "portable_fingerprint": list(portable_fingerprint),
            "members": members,
        },
    )
    return index_path


def _verified_written_members(
    archive: tarfile.TarFile,
    written: Sequence[tarfile.TarInfo],
    size: int,
) -> Iterator[tarfile.TarInfo]:
    """Verify closed writer output with header seeks, not a payload reread."""

    end = 0
    for actual, expected in zip_longest(archive, written):
        if (
            actual is None
            or expected is None
            or not actual.isreg()
            or (actual.name, actual.offset, actual.offset_data, actual.size)
            != (expected.name, expected.offset, expected.offset_data, expected.size)
        ):
            raise ValueError("Closed view shard does not match written members.")
        end = actual.offset_data + (
            (actual.size + tarfile.BLOCKSIZE - 1)
            // tarfile.BLOCKSIZE
            * tarfile.BLOCKSIZE
        )
        yield actual
    closed_size = (
        (end + 2 * tarfile.BLOCKSIZE + tarfile.RECORDSIZE - 1)
        // tarfile.RECORDSIZE
        * tarfile.RECORDSIZE
    )
    if size != closed_size:
        raise ValueError("Closed view shard has an unexpected length.")
    archive.fileobj.seek(end)
    padding = archive.fileobj.read(closed_size - end)
    if padding != b"\x00" * (closed_size - end):
        raise ValueError("Closed view shard has invalid end padding.")


def _torch_payload(
    sample_index: int,
    value: Any,
) -> Payload:
    tensor = _maybe_tensor(value)
    payload_value = tensor if tensor is not None else value
    buffer = BytesIO()
    torch.save(payload_value, buffer)
    return Payload(
        key=f"{_sample_key(sample_index)}.pt",
        data=buffer.getvalue(),
    )


def _waveform_payload(
    sample_index: int,
    value: Any,
) -> Payload:
    waveform, sample_rate = _waveform_value(value)
    buffer = BytesIO()
    torch.save((waveform, sample_rate), buffer)
    return Payload(
        key=f"{_sample_key(sample_index)}.pt",
        data=buffer.getvalue(),
    )


def _file_payload(
    sample_index: int,
    value: Any,
) -> Payload:
    if isinstance(value, FileBytes):
        data = value.data
        suffix = value.suffix
    elif isinstance(value, bytes):
        data = value
        suffix = ".bin"
    elif isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(path)
        data = path.read_bytes()
        suffix = path.suffix if path.suffix else ".bin"
    else:
        raise TypeError("file views must be FileBytes, bytes, or a filesystem path.")
    return Payload(
        key=f"{_sample_key(sample_index)}{suffix}",
        data=data,
    )


def _text_payload(
    sample_index: int,
    value: Any,
) -> Payload:
    if not isinstance(value, str):
        raise TypeError("text views must be strings.")
    data = value.encode("utf-8")
    return Payload(
        key=f"{_sample_key(sample_index)}.txt",
        data=data,
    )


def _sample_key(sample_index: int) -> str:
    if sample_index < 0:
        raise ValueError("sample_index must be non-negative.")
    return f"{sample_index:012d}"


def _maybe_tensor(value: Any) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous()
    if isinstance(value, (int, float, bool, list, tuple)):
        try:
            return torch.as_tensor(value).contiguous()
        except (TypeError, ValueError):
            return None
    return None


def _waveform_value(value: Any) -> tuple[torch.Tensor, int]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("waveform views must be (waveform, sample_rate).")
    waveform, sample_rate = value
    if not isinstance(waveform, torch.Tensor):
        waveform = torch.as_tensor(waveform)
    waveform = waveform.detach().cpu().contiguous()
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool):
        raise TypeError("waveform sample_rate must be an integer.")
    return waveform, sample_rate


def _validate_payload_key(key: str) -> None:
    validate_path_segment("View payload key", key)


def _payload_members(archive: tarfile.TarFile) -> dict[str, tarfile.TarInfo]:
    members: dict[str, tarfile.TarInfo] = {}
    for count, member in enumerate(archive, start=1):
        if count > _MAX_UNINDEXED_PAYLOAD_MEMBERS:
            raise ValueError(
                "View shard has no usable payload offset index and exceeds "
                f"the {_MAX_UNINDEXED_PAYLOAD_MEMBERS}-member fallback limit; "
                "run rebuild_store_payload_indexes() before reading it."
            )
        if not member.isfile():
            continue
        if member.name in members:
            raise ValueError(f"View shard has duplicate payload key {member.name!r}.")
        _validate_payload_key(member.name)
        members[member.name] = member
    return members


def _payload_shard_path(
    root: str | Path,
    view: tuple[Role, Modality, View],
    entry: ViewManifestEntry,
) -> Path:
    _validate_payload_key(entry.key)
    shard_path = view_shard_path(root, view, entry.shard)
    if not shard_path.is_file():
        raise FileNotFoundError(shard_path)
    return shard_path


def _read_payload_index(
    shard_path: Path,
    fingerprint: _StatFingerprint,
) -> dict[str, tarfile.TarInfo] | None:
    index_path = shard_path.with_name(f"{shard_path.name}.index.json")
    try:
        data = read_json(index_path)
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version != PAYLOAD_INDEX_VERSION
    ):
        return None
    raw_fingerprint = data.get("fingerprint")
    fingerprint_matches = (
        isinstance(raw_fingerprint, list)
        and len(raw_fingerprint) == len(fingerprint)
        and all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in raw_fingerprint
        )
        and tuple(raw_fingerprint) == fingerprint
    )
    raw_portable = data.get("portable_fingerprint")
    portable = (fingerprint[2], fingerprint[3])
    portable_matches = (
        isinstance(raw_portable, list)
        and len(raw_portable) == len(portable)
        and all(
            isinstance(value, int) and not isinstance(value, bool)
            for value in raw_portable
        )
        and tuple(raw_portable) == portable
    )
    if not fingerprint_matches and not portable_matches:
        return None
    raw_members = data.get("members")
    if not isinstance(raw_members, dict):
        return None
    members: dict[str, tarfile.TarInfo] = {}
    for name, raw_member in raw_members.items():
        try:
            _validate_payload_key(name)
        except (TypeError, ValueError):
            return None
        if not isinstance(raw_member, dict):
            return None
        offset = raw_member.get("offset")
        size = raw_member.get("size")
        if (
            not isinstance(offset, int)
            or isinstance(offset, bool)
            or offset < 0
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
            or offset < tarfile.BLOCKSIZE
            or offset % tarfile.BLOCKSIZE != 0
            or offset > fingerprint[2]
            or size > fingerprint[2] - offset
        ):
            return None
        member = tarfile.TarInfo(name)
        member.offset_data = offset
        member.size = size
        members[name] = member
    return members


def _indexed_member_matches(
    archive: tarfile.TarFile,
    member: tarfile.TarInfo,
    key: str,
) -> bool:
    offset = member.offset_data
    if offset < tarfile.BLOCKSIZE or offset % tarfile.BLOCKSIZE != 0:
        return False
    fileobj = archive.fileobj
    if fileobj is None:
        return False
    position: int | None = None
    try:
        position = fileobj.tell()
        fileobj.seek(offset - tarfile.BLOCKSIZE)
        header = fileobj.read(tarfile.BLOCKSIZE)
        if len(header) != tarfile.BLOCKSIZE:
            return False
        actual = tarfile.TarInfo.frombuf(
            header,
            archive.encoding,
            archive.errors,
        )
        return actual.isreg() and actual.name == key and actual.size == member.size
    except (EOFError, IndexError, OSError, tarfile.TarError, ValueError):
        return False
    finally:
        if position is not None:
            try:
                fileobj.seek(position)
            except OSError:
                pass
