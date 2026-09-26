"""A small, durable three-slot cache for datasets larger than local storage.

``VirtualDisk`` is intentionally a storage primitive, rather than a dataset
source.  It keeps two bounded data slots and one fixed metadata slot:

* ``active`` is leased by training readers;
* ``prefetch`` is filled by a downloader/processor in the background; and
* ``metadata`` is never rotated and is suitable for immutable dataset facts.

The state file is the only authority for slot roles.  A staged slot becomes
visible only after its complete directory has been moved into place and the
state has been atomically published.  Rotation takes an exclusive lease on
the active slot, so it naturally waits for outstanding readers to finish.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

from ._io.files import atomic_write_bytes
from ._io.locking import FileLease, FileLock, FileLockError
from ._validation import optional_positive_float, positive_float, positive_int

if TYPE_CHECKING:
    from .dataset.abc import AnyDataset


_STATE_VERSION = 1
_DEFAULT_SLOT_BYTES = 100 * 1024**3
_DEFAULT_INITIALIZATION_LOCK_TIMEOUT = 30.0
_DATA_DIR = "data"
_METADATA_CHUNK = "__metadata__"
_SLOT_ROLES = frozenset({"active", "prefetch", "metadata"})
_SLOT_STATES = frozenset({"empty", "staging", "active", "ready", "stale"})
_LOG = logging.getLogger(__name__)


class VirtualDiskError(RuntimeError):
    """Base error for virtual-disk lifecycle and state failures."""


class VirtualDiskCapacityError(VirtualDiskError):
    """A staged chunk or metadata update exceeds its slot quota."""


class VirtualDiskBusyError(VirtualDiskError):
    """The requested operation cannot proceed while a slot is in use."""


class VirtualDiskEmptyError(VirtualDiskError):
    """The active slot does not contain a committed chunk."""


class VirtualDiskRole(str, Enum):
    """Stable logical roles assigned to the three physical directories."""

    ACTIVE = "active"
    PREFETCH = "prefetch"
    METADATA = "metadata"


@dataclass(frozen=True)
class VirtualDiskStatus:
    """A read-only snapshot of the ring state."""

    generation: int
    active_chunk: str | None
    prefetch_chunk: str | None
    prefetch_ready: bool
    metadata_bytes: int
    active_path: Path
    prefetch_path: Path
    metadata_path: Path


class ActiveChunk:
    """A leased active chunk.

    The lease must be closed after the reader has finished the chunk.  Keeping
    it open prevents rotation and therefore prevents the old active directory
    from being reused while a training worker still reads it.
    """

    def __init__(
        self,
        disk: VirtualDisk,
        *,
        chunk_id: str,
        generation: int,
        path: Path,
        lease: FileLease,
    ) -> None:
        self._disk = disk
        self.chunk_id = chunk_id
        self.generation = generation
        self.path = path
        self._lease = lease
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._lease.close()

    def __enter__(self) -> ActiveChunk:
        if self._closed:
            raise RuntimeError("active chunk lease is closed")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class StagingChunk:
    """Process-local producer scope held by the existing prefetch lease.

    Prepared sources live below ``path/.sources`` until this scope exits. Phase
    checks include sources AND output; they are not filesystem hard quotas.
    Never retain a prepared source, Arrow row or raw handle past this scope.
    """

    def __init__(self, path: Path, slot_bytes: int) -> None:
        self.path = path
        self._slot_bytes = slot_bytes
        self._pid = os.getpid()
        self._resources = ExitStack()
        self._source_root = path / ".sources"
        self._closed = False
        self._failed = False
        self._owns_sources = False
        self._status: VirtualDiskStatus | None = None
        self.peak_observed_bytes: int = 0

    def prepare(self, dataset: AnyDataset) -> AnyDataset:
        """Prepare a fresh dataset without touching its persistent cache."""
        self._ensure_open()
        try:
            remaining = self._slot_bytes - self.check_capacity()
            if remaining <= 0:
                raise VirtualDiskCapacityError(
                    "no space remains for source preparation"
                )
            if not self._owns_sources:
                self._source_root.mkdir()
                self._owns_sources = True
            result = self._resources.enter_context(
                dataset.prepared(self._source_root, max_bytes=remaining)
            )
            self.check_capacity()
            return result
        except BaseException:
            self._failed = True
            raise

    def check_capacity(self) -> int:
        """Check current aggregate bytes; return the observed size, not peak I/O."""
        self._ensure_open()
        return self._measure()

    def _measure(self) -> int:
        if self.path.is_symlink() or not self.path.is_dir():
            self._failed = True
            raise VirtualDiskError("staging directory was replaced")
        try:
            size = _tree_bytes(self.path)
            self.peak_observed_bytes = max(self.peak_observed_bytes, size)
            if size > self._slot_bytes:
                raise VirtualDiskCapacityError(
                    f"staging uses {size} bytes, exceeding slot quota {self._slot_bytes}"
                )
            return size
        except BaseException:
            self._failed = True
            raise

    def _ensure_open(self) -> None:
        if os.getpid() != self._pid:
            raise RuntimeError("staging scope cannot cross process boundaries")
        if self._closed:
            raise RuntimeError("staging scope is closed")
        if self._failed:
            raise VirtualDiskError("staging scope has failed")

    def _close(self) -> None:
        if os.getpid() != self._pid:
            raise RuntimeError("staging scope cannot cross process boundaries")
        if self._closed:
            return
        self._closed = True
        # Close every registered source BEFORE deleting its files. If closing
        # fails, leave residue for the ordinary failed-stage recovery path.
        self._resources.close()
        try:
            # A backend may flush more bytes at close; never hide those writes
            # by deleting scratch before accounting for it.
            self._measure()
        finally:
            if self._owns_sources:
                if self.path.is_symlink() or not self.path.is_dir():
                    raise VirtualDiskError(
                        "staging directory was replaced before cleanup"
                    )
                if self._source_root.is_symlink():
                    self._source_root.unlink()
                elif self._source_root.exists():
                    shutil.rmtree(self._source_root)
                _LOG.info(
                    "staging sources released: path=%s peak_observed_bytes=%d",
                    self.path,
                    self.peak_observed_bytes,
                )

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError("staging scope cannot be pickled or sent to workers")


class VirtualDisk:
    """A durable two-data-slot ring plus one persistent metadata slot.

    ``slot_bytes`` and ``metadata_bytes`` are logical quotas.  The class does
    not preallocate sparse files, which makes it safe to develop and test on a
    smaller machine while retaining the same 100 GiB-per-slot deployment
    configuration.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        slot_bytes: int = _DEFAULT_SLOT_BYTES,
        metadata_bytes: int | None = None,
        lock_wait_timeout: float | None = None,
        poll_interval: float = 0.2,
    ) -> None:
        self.root: Path = Path(root).expanduser().resolve()
        self.slot_bytes: int = positive_int("slot_bytes", slot_bytes)
        self.metadata_bytes: int = (
            self.slot_bytes
            if metadata_bytes is None
            else positive_int("metadata_bytes", metadata_bytes)
        )
        self.lock_wait_timeout: float | None = optional_positive_float(
            "lock_wait_timeout", lock_wait_timeout
        )
        self.poll_interval: float = positive_float("poll_interval", poll_interval)
        self._state_path = self.root / "state.json"
        self._lock_path = self.root / "state.lock"
        self._mutex = threading.RLock()
        self._executor: ThreadPoolExecutor | None = None
        self._closed = False
        self._closing = False
        self._initialize()

    def __enter__(self) -> Self:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        with self._mutex:
            if self._closed or self._closing:
                return
            self._closing = True
            executor = self._executor
            self._executor = None
        try:
            if executor is not None:
                executor.shutdown(wait=True)
        finally:
            with self._mutex:
                self._closing = False
                self._closed = True

    @property
    def active_path(self) -> Path:
        return self.status().active_path

    @property
    def prefetch_path(self) -> Path:
        return self.status().prefetch_path

    @property
    def metadata_path(self) -> Path:
        return self.status().metadata_path

    def status(self) -> VirtualDiskStatus:
        """Return the current role and chunk snapshot without opening payloads."""

        with self._state_lock(reading=True) as state:
            return self._status_from_state(state)

    def acquire_active(self) -> ActiveChunk:
        """Lease the committed active chunk for training I/O."""

        self._ensure_open()
        with self._state_lock(reading=True) as state:
            active = self._slot_for_role(state, VirtualDiskRole.ACTIVE.value)
            if active["state"] != "active" or active["chunk_id"] is None:
                raise VirtualDiskEmptyError("active slot has no committed chunk")
            slot_id = int(active["slot_id"])
            chunk_id = active["chunk_id"]
            generation = int(state["generation"])
        slot_path = self._slot_path(slot_id)
        lease = FileLease(
            slot_path / ".active.lease",
            mode="shared",
            wait_timeout=self.lock_wait_timeout,
            poll_interval=self.poll_interval,
        )
        try:
            lease.acquire()
        except (TimeoutError, FileLockError, OSError) as exc:
            raise VirtualDiskBusyError("active slot is being rotated") from exc
        with self._state_lock(reading=True) as state:
            current = self._slot_for_role(state, VirtualDiskRole.ACTIVE.value)
            if (
                current["slot_id"] != slot_id
                or current["chunk_id"] != chunk_id
                or current["state"] != "active"
                or int(state["generation"]) != generation
            ):
                lease.close()
                raise VirtualDiskBusyError("active chunk changed while opening")
        return ActiveChunk(
            self,
            chunk_id=chunk_id,
            generation=generation,
            path=slot_path / _DATA_DIR,
            lease=lease,
        )

    def stage_chunk(
        self,
        chunk_id: str,
        producer: Callable[[Path], Any],
    ) -> VirtualDiskStatus:
        """Download/process one chunk into the prefetch slot and commit it.

        ``producer`` receives an empty temporary directory.  It may create any
        regular files below that directory.  Symlinks are rejected so a
        producer cannot make the quota or cleanup operation escape the cache.
        """

        if not callable(producer):
            raise TypeError("producer must be callable.")
        with self.staging(chunk_id) as staged:
            producer(staged.path)
        if staged._status is None:
            raise VirtualDiskError("staging did not publish a status")
        return staged._status

    @contextmanager
    def staging(self, chunk_id: str) -> Iterator[StagingChunk]:
        """Lease a producer scope; publish only after all scoped sources close.

        Interrupted stages use the same recovery and active-reader protection
        as ``stage_chunk``. No fourth payload area or global cache is created.
        """

        self._ensure_open()
        _validate_chunk_id(chunk_id)
        with self._state_lock() as state:
            prefetch = self._slot_for_role(state, VirtualDiskRole.PREFETCH.value)
            if prefetch["state"] not in {"empty", "stale"}:
                raise VirtualDiskBusyError(
                    "prefetch slot is already staging or contains a ready chunk"
                )
            prefetch_path = self._slot_path(int(prefetch["slot_id"]))
            prefetch_slot_id = int(prefetch["slot_id"])
        prefetch_lease = FileLease(
            prefetch_path / ".prefetch.lease",
            mode="exclusive",
            wait_timeout=self.lock_wait_timeout,
            poll_interval=self.poll_interval,
        )
        try:
            prefetch_lease.acquire()
        except (TimeoutError, FileLockError, OSError) as exc:
            raise VirtualDiskBusyError("prefetch slot is in use") from exc
        slot_data = prefetch_path / _DATA_DIR
        staged = StagingChunk(slot_data, self.slot_bytes)
        try:
            with self._state_lock() as state:
                prefetch = self._slot_for_role(state, VirtualDiskRole.PREFETCH.value)
                if int(prefetch["slot_id"]) != prefetch_slot_id or prefetch[
                    "state"
                ] not in {"empty", "stale"}:
                    raise VirtualDiskBusyError(
                        "prefetch slot is already staging or contains a ready chunk"
                    )
                prefetch["state"] = "staging"
                prefetch["chunk_id"] = chunk_id
                prefetch["bytes_used"] = 0
                self._write_state(state)
            # The prefetch slot itself is the only writable data area.  A
            # separate incoming tree would temporarily require a fourth
            # payload slot at the moment a stale chunk is still retained.
            _clear_directory(slot_data)
            try:
                yield staged
                staged._ensure_open()
            finally:
                staged._close()
            if slot_data.is_symlink() or not slot_data.is_dir():
                raise VirtualDiskError("prefetch producer must leave a directory")
            _reject_symlinks(slot_data)
            size = _tree_bytes(slot_data)
            if size > self.slot_bytes:
                raise VirtualDiskCapacityError(
                    f"chunk {chunk_id!r} uses {size} bytes, exceeding "
                    f"slot quota {self.slot_bytes}"
                )
            with self._state_lock() as state:
                prefetch = self._slot_for_role(state, VirtualDiskRole.PREFETCH.value)
                if prefetch["state"] != "staging" or prefetch["chunk_id"] != chunk_id:
                    raise VirtualDiskBusyError(
                        "prefetch slot changed while the producer was running"
                    )
                prefetch["state"] = "ready"
                prefetch["bytes_used"] = size
                self._write_state(state)
                staged._status = self._status_from_state(state)
        except BaseException:
            if os.getpid() != staged._pid:
                # An inherited generator must never abort its parent's stage.
                raise
            with self._state_lock() as state:
                prefetch = self._slot_for_role(state, VirtualDiskRole.PREFETCH.value)
                if prefetch["state"] == "staging" and prefetch["chunk_id"] == chunk_id:
                    prefetch["state"] = "empty"
                    prefetch["chunk_id"] = None
                    prefetch["bytes_used"] = 0
                    self._write_state(state)
            raise
        finally:
            prefetch_lease.close()

    def reconstruct(
        self,
        chunk_id: str,
        producer: Callable[[Path], Any],
        *,
        generation: int,
        identity: str,
        validate: Callable[[Path], None],
    ) -> VirtualDiskStatus:
        """Rebuild one verified active chunk in an unused replacement ring."""
        self._ensure_open()
        _validate_chunk_id(chunk_id)
        generation = positive_int("generation", generation)
        if (
            not isinstance(identity, str)
            or len(identity) != 64
            or any(character not in "0123456789abcdef" for character in identity)
        ):
            raise ValueError("reconstruction identity must be a lowercase SHA256")
        if not callable(producer) or not callable(validate):
            raise TypeError("reconstruction producer and validator must be callable")
        with self._state_lock() as state, ExitStack() as leases:
            if state != _new_state(self.slot_bytes, self.metadata_bytes):
                raise VirtualDiskBusyError("reconstruction requires an unused ring")
            for slot_id in range(3):
                if any((self._slot_path(slot_id) / _DATA_DIR).iterdir()):
                    raise VirtualDiskBusyError("reconstruction requires empty payloads")
            for slot_id, name in ((0, ".active.lease"), (1, ".prefetch.lease")):
                lease = FileLease(
                    self._slot_path(slot_id) / name,
                    mode="exclusive",
                    wait_timeout=0.01,
                    poll_interval=0.001,
                )
                try:
                    lease.acquire()
                except (TimeoutError, FileLockError, OSError) as exc:
                    raise VirtualDiskBusyError("replacement ring is in use") from exc
                leases.callback(lease.close)
            path = self._slot_path(1) / _DATA_DIR
            scope = StagingChunk(path, self.slot_bytes)
            try:
                producer(path)
                scope._ensure_open()
            finally:
                scope._close()
            scope._measure()
            validate(path)
            # The validator is caller code and may inspect or touch the tree.
            # Recheck quota and path integrity at the actual publication edge.
            size = scope._measure()
            for entry in path.rglob("*"):
                if entry.is_file():
                    with entry.open("rb") as stream:
                        os.fsync(stream.fileno())
            directories = sorted(
                (entry for entry in path.rglob("*") if entry.is_dir()),
                key=lambda entry: len(entry.parts),
                reverse=True,
            )
            for directory in directories:
                _fsync_directory_strict(directory)
            _fsync_directory_strict(path)
            _fsync_directory_strict(path.parent)
            active = self._slot_for_role(state, VirtualDiskRole.ACTIVE.value)
            prefetch = self._slot_for_role(state, VirtualDiskRole.PREFETCH.value)
            active.update(role="prefetch")
            prefetch.update(
                role="active", state="active", chunk_id=chunk_id, bytes_used=size
            )
            state["generation"] = generation
            state["reconstruction"] = {
                "identity": identity,
                "chunk_id": chunk_id,
                "generation": generation,
            }
            self._write_state(state)
            return self._status_from_state(state)

    def prefetch_async(
        self,
        chunk_id: str,
        producer: Callable[[Path], Any],
    ) -> Future[VirtualDiskStatus]:
        """Run :meth:`stage_chunk` in the single bounded prefetch worker."""

        self._ensure_open()
        with self._mutex:
            if self._closing:
                raise RuntimeError("virtual disk is closing")
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="anydataset-prefetch",
                )
            return self._executor.submit(self.stage_chunk, chunk_id, producer)

    def rotate(self) -> VirtualDiskStatus:
        """Promote the ready prefetch chunk and demote the old active slot.

        The exclusive active lease makes this operation wait for all active
        readers.  The old active directory is marked ``stale`` and is cleared
        by the next staging operation, so a process crash cannot expose a
        half-cleared active chunk.
        """

        self._ensure_open()
        with self._state_lock() as state:
            active = self._slot_for_role(state, VirtualDiskRole.ACTIVE.value)
            prefetch = self._slot_for_role(state, VirtualDiskRole.PREFETCH.value)
            if prefetch["state"] != "ready" or prefetch["chunk_id"] is None:
                raise VirtualDiskEmptyError("prefetch slot has no ready chunk")
            active_slot_id = int(active["slot_id"])
            active_chunk_id = active["chunk_id"]
            prefetch_slot_id = int(prefetch["slot_id"])
            prefetch_chunk_id = prefetch["chunk_id"]
            generation = int(state["generation"])
            active_role = active["role"]
            prefetch_role = prefetch["role"]
        lease = FileLease(
            self._slot_path(active_slot_id) / ".active.lease",
            mode="exclusive",
            wait_timeout=self.lock_wait_timeout,
            poll_interval=self.poll_interval,
        )
        try:
            lease.acquire()
        except (TimeoutError, FileLockError, OSError) as exc:
            raise VirtualDiskBusyError("active slot still has readers") from exc
        try:
            with self._state_lock() as state:
                active = self._slot_for_role(state, VirtualDiskRole.ACTIVE.value)
                prefetch = self._slot_for_role(state, VirtualDiskRole.PREFETCH.value)
                if (
                    int(state["generation"]) != generation
                    or active["slot_id"] != active_slot_id
                    or active["chunk_id"] != active_chunk_id
                    or prefetch["slot_id"] != prefetch_slot_id
                    or prefetch["chunk_id"] != prefetch_chunk_id
                    or prefetch["state"] != "ready"
                ):
                    raise VirtualDiskBusyError(
                        "virtual-disk state changed during rotate"
                    )
                active.update(
                    role=prefetch_role,
                    state="stale",
                    bytes_used=int(active["bytes_used"]),
                )
                prefetch.update(
                    role=active_role,
                    state="active",
                    bytes_used=int(prefetch["bytes_used"]),
                )
                state["generation"] = generation + 1
                self._write_state(state)
                result = self._status_from_state(state)
        finally:
            lease.close()
        return result

    def put_metadata(self, key: str, value: Any) -> None:
        """Persist one JSON-compatible metadata value in the fixed slot."""

        _validate_metadata_key(key)
        try:
            payload = (
                json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n"
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise TypeError("metadata value must be JSON serializable") from exc
        with self._state_lock() as state:
            metadata = self._slot_for_role(state, VirtualDiskRole.METADATA.value)
            path = self._metadata_file(key, int(metadata["slot_id"]))
            old_size = path.stat().st_size if path.exists() else 0
            current = _tree_bytes(path.parent)
            projected = current - old_size + len(payload)
            if projected > self.metadata_bytes:
                raise VirtualDiskCapacityError(
                    f"metadata update uses {projected} bytes, exceeding "
                    f"metadata quota {self.metadata_bytes}"
                )
            atomic_write_bytes(path, payload)
            metadata["bytes_used"] = projected
            self._write_state(state)

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Read one metadata value, returning ``default`` when absent."""

        _validate_metadata_key(key)
        with self._state_lock() as state:
            metadata = self._slot_for_role(state, VirtualDiskRole.METADATA.value)
            path = self._metadata_file(key, int(metadata["slot_id"]))
            if not path.exists():
                return default
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise VirtualDiskError(f"invalid metadata file: {path}") from exc

    def _initialize(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for slot_id in range(3):
            (self._slot_path(slot_id) / _DATA_DIR).mkdir(parents=True, exist_ok=True)
        with self._state_lock(initializing=True) as state:
            self._recover_state(state)
            self._write_state(state)

    @contextmanager
    def _state_lock(
        self,
        *,
        initializing: bool = False,
        reading: bool = False,
    ) -> Iterator[dict[str, Any]]:
        self._ensure_open(allow_initializing=True)
        wait_timeout = self.lock_wait_timeout
        if (initializing or reading) and wait_timeout is None:
            wait_timeout = _DEFAULT_INITIALIZATION_LOCK_TIMEOUT
        with self._mutex:
            with FileLock(
                self._lock_path,
                wait_timeout=wait_timeout,
                poll_interval=self.poll_interval,
            ):
                state = self._read_state()
                yield state

    def _read_state(self) -> dict[str, Any]:
        if not self._state_path.exists():
            return _new_state(self.slot_bytes, self.metadata_bytes)
        try:
            state = json.loads(self._state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise VirtualDiskError(
                f"invalid virtual-disk state: {self._state_path}"
            ) from exc
        _validate_state(state)
        configured_slot = state.get("slot_bytes")
        configured_metadata = state.get("metadata_bytes")
        if configured_slot is None or configured_metadata is None:
            # State written by the initial development version did not carry
            # the logical quota.  Adopt the caller's values once, then pin
            # them in the durable descriptor for all later openers.
            state["slot_bytes"] = self.slot_bytes
            state["metadata_bytes"] = self.metadata_bytes
        elif (configured_slot, configured_metadata) != (
            self.slot_bytes,
            self.metadata_bytes,
        ):
            raise VirtualDiskError(
                "virtual-disk quota configuration does not match state: "
                f"state=({configured_slot}, {configured_metadata}), "
                f"requested=({self.slot_bytes}, {self.metadata_bytes})"
            )
        return state

    def _write_state(self, state: Mapping[str, Any]) -> None:
        payload = (json.dumps(state, sort_keys=True, indent=2) + "\n").encode("utf-8")
        atomic_write_bytes(self._state_path, payload)

    def _recover_state(self, state: dict[str, Any]) -> None:
        prefetch = self._slot_for_role(state, VirtualDiskRole.PREFETCH.value)
        if prefetch["state"] == "staging":
            lease = FileLease(
                self._slot_path(int(prefetch["slot_id"])) / ".prefetch.lease",
                mode="exclusive",
                wait_timeout=0.01,
                poll_interval=0.001,
            )
            try:
                lease.acquire()
            except (TimeoutError, FileLockError, OSError):
                # A live producer owns the lease; its staging directory is not
                # recoverable residue and must remain untouched.
                return
            try:
                _clear_directory(self._slot_path(int(prefetch["slot_id"])) / _DATA_DIR)
                prefetch.update(state="empty", chunk_id=None, bytes_used=0)
            finally:
                lease.close()
        # No producer owns the prefetch lease.  Any incoming directory is now
        # unambiguously orphaned (for example after a crash before the state
        # transition) and can be reclaimed safely.
        for incoming in self.root.glob(".incoming-*"):
            _clear_directory(incoming)

    def _status_from_state(self, state: Mapping[str, Any]) -> VirtualDiskStatus:
        active = self._slot_for_role(state, VirtualDiskRole.ACTIVE.value)
        prefetch = self._slot_for_role(state, VirtualDiskRole.PREFETCH.value)
        metadata = self._slot_for_role(state, VirtualDiskRole.METADATA.value)
        metadata_path = self._slot_path(int(metadata["slot_id"])) / _DATA_DIR
        return VirtualDiskStatus(
            generation=int(state["generation"]),
            active_chunk=active["chunk_id"],
            prefetch_chunk=prefetch["chunk_id"],
            prefetch_ready=prefetch["state"] == "ready",
            metadata_bytes=_tree_bytes(metadata_path),
            active_path=self._slot_path(int(active["slot_id"])) / _DATA_DIR,
            prefetch_path=self._slot_path(int(prefetch["slot_id"])) / _DATA_DIR,
            metadata_path=metadata_path,
        )

    def _metadata_file(self, key: str, slot_id: int) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self._slot_path(slot_id) / _DATA_DIR / f"metadata-{digest}.json"

    def _slot_path(self, slot_id: int) -> Path:
        return self.root / f"slot-{slot_id}"

    @staticmethod
    def _slot_for_role(state: Mapping[str, Any], role: str) -> dict[str, Any]:
        for slot in state["slots"]:
            if slot["role"] == role:
                return slot
        raise VirtualDiskError(f"state has no slot with role {role!r}")

    def _ensure_open(self, *, allow_initializing: bool = False) -> None:
        if self._closed and not allow_initializing:
            raise RuntimeError("virtual disk is closed")


def _new_state(slot_bytes: int, metadata_bytes: int) -> dict[str, Any]:
    return {
        "version": _STATE_VERSION,
        "slot_bytes": slot_bytes,
        "metadata_bytes": metadata_bytes,
        "generation": 0,
        "slots": [
            {
                "slot_id": 0,
                "role": "active",
                "state": "empty",
                "chunk_id": None,
                "bytes_used": 0,
            },
            {
                "slot_id": 1,
                "role": "prefetch",
                "state": "empty",
                "chunk_id": None,
                "bytes_used": 0,
            },
            {
                "slot_id": 2,
                "role": "metadata",
                "state": "ready",
                "chunk_id": _METADATA_CHUNK,
                "bytes_used": 0,
            },
        ],
    }


def _validate_state(state: Any) -> None:
    if not isinstance(state, dict) or state.get("version") != _STATE_VERSION:
        raise VirtualDiskError("unsupported virtual-disk state version")
    if not isinstance(state.get("generation"), int) or state["generation"] < 0:
        raise VirtualDiskError("virtual-disk generation must be non-negative")
    slots = state.get("slots")
    if not isinstance(slots, list) or len(slots) != 3:
        raise VirtualDiskError("virtual-disk state must contain three slots")
    roles: set[str] = set()
    ids: set[int] = set()
    for slot in slots:
        if not isinstance(slot, dict):
            raise VirtualDiskError("virtual-disk slot state must be an object")
        slot_id, role, slot_state = (
            slot.get("slot_id"),
            slot.get("role"),
            slot.get("state"),
        )
        if not isinstance(slot_id, int) or slot_id not in {0, 1, 2} or slot_id in ids:
            raise VirtualDiskError("virtual-disk slot ids must be unique 0, 1, 2")
        if role not in _SLOT_ROLES or role in roles:
            raise VirtualDiskError(
                "virtual-disk roles must be unique active/prefetch/metadata"
            )
        if slot_state not in _SLOT_STATES:
            raise VirtualDiskError("invalid virtual-disk slot state")
        if not isinstance(slot.get("bytes_used"), int) or slot["bytes_used"] < 0:
            raise VirtualDiskError("virtual-disk bytes_used must be non-negative")
        chunk_id = slot.get("chunk_id")
        if chunk_id is not None and (not isinstance(chunk_id, str) or not chunk_id):
            raise VirtualDiskError("virtual-disk chunk_id must be a string or null")
        ids.add(slot_id)
        roles.add(role)
    metadata = next(slot for slot in slots if slot["role"] == "metadata")
    if metadata["chunk_id"] != _METADATA_CHUNK:
        raise VirtualDiskError("metadata slot identity cannot change")


def _validate_chunk_id(value: str) -> None:
    if not isinstance(value, str) or not value or value in {".", ".."}:
        raise ValueError("chunk_id must be a non-empty string")
    if "/" in value or "\\" in value:
        raise ValueError("chunk_id cannot contain path separators")


def _validate_metadata_key(value: str) -> None:
    if not isinstance(value, str) or not value:
        raise TypeError("metadata key must be a non-empty string")


def _reject_symlinks(path: Path) -> None:
    for entry in path.rglob("*"):
        if entry.is_symlink():
            raise VirtualDiskError(
                f"symlinks are not allowed in virtual-disk chunks: {entry}"
            )


def _tree_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for entry in path.rglob("*"):
        if entry.is_symlink():
            raise VirtualDiskError(f"symlinks are not allowed: {entry}")
        if entry.is_file():
            total += entry.stat().st_size
    return total


def _fsync_directory_strict(path: Path) -> None:
    """Fsync a directory and propagate errors before durable publication."""
    directory_flag = getattr(os, "O_DIRECTORY", None)
    if directory_flag is None:
        raise VirtualDiskError("strict directory fsync is unavailable on this platform")
    descriptor = os.open(path, os.O_RDONLY | directory_flag)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _clear_directory(path: Path) -> None:
    if path.exists():
        if path.is_symlink() or not path.is_dir():
            path.unlink()
        else:
            shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


__all__ = [
    "ActiveChunk",
    "StagingChunk",
    "VirtualDisk",
    "VirtualDiskCapacityError",
    "VirtualDiskBusyError",
    "VirtualDiskEmptyError",
    "VirtualDiskError",
    "VirtualDiskRole",
    "VirtualDiskStatus",
]
