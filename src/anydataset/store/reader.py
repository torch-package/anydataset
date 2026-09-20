from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, cast

from .._io.files import StatFingerprint as _StatFingerprint
from .._io.files import atomic_write_bytes, stat_fingerprint
from .._io.locking import FileLock
from .._io.permissions import use_permissions, validate_permissions
from .._runtime.cancellation import acquire
from ..cache import anydataset_home
from ..dataset.abc import MapStyleABC
from ..dataset._shuffle import (
    planned_shuffle_length,
    rank_local_index_shuffle_groups,
)
from ..types import Source, Spec, item
from ..types.language import remap_lang
from ..permissions import WritePermissions
from ._identity import materialized_universe_id
from ._lifecycle import ResourceStack
from ._pickle_state import decode_pickle_state, validate_pickle_fields
from ._refs import view_path
from .payload.files import StoreFilesLease, lease_store_files, payload_path, store_id
from .manifest.index import (
    SampleManifestSequence,
    StoreView,
    StoreViews,
    ViewEntryIndex as ViewEntryIndex,
)
from .manifest.schema import (
    DatasetManifest,
    SampleManifestEntry,
    ViewManifestEntry,
)
from .manifest.io import (
    ManifestParquetCache,
    manifest_parquet_cache,
    read_sample_manifest_index,
    sample_manifest_layout,
)
from .payload.groups import (
    PayloadGroupCache,
    iter_sequential_payload_groups,
    iter_payload_groups_from_sidecar,
    payload_groups,
    payload_groups_sidecar_is_large,
    prefix_payload_groups,
)
from .paths import samples_parquet_path
from ._discovery import (
    discover_views as _discover_views,
    read_store_manifest,
    validate_dataset_root as _validate_dataset_root,
)
from ._discovery import read_store_views as read_store_views
from .payload.archive import PayloadCache, read_payload_bytes
from ._metadata import MetadataCatalog
from .jsonio import read_json

if TYPE_CHECKING:
    from ..dataset.metadata import Metadata


_VALIDATED_SAMPLE_INDEXES: set[tuple[str, int, _StatFingerprint]] = set()
_SAMPLE_INDEX_VALIDATION_VERSION = 2
_SAMPLE_ID_SET_LIMIT = 1_000_000
STORE_DATASET_PICKLE_VERSION = 4
FileMode = Literal["path", "bytes"]

_STORE_DATASET_PICKLE_FIELDS = frozenset(
    {
        "root",
        "manifest",
        "samples",
        "views",
        "_file_lease",
        "_payloads",
        "_unsafe_pickle_payloads",
        "_file_mode",
        "_payload_group_cache",
        "_manifest_cache",
        "_resource_state",
        "_resources",
        "_cache_permissions",
    }
)
_STORE_DATASET_PICKLE_V3_FIELDS = _STORE_DATASET_PICKLE_FIELDS - {"_cache_permissions"}
_STORE_DATASET_PICKLE_V2_FIELDS = _STORE_DATASET_PICKLE_V3_FIELDS - {"_resources"}
_STORE_DATASET_PICKLE_V1_FIELDS = _STORE_DATASET_PICKLE_V2_FIELDS - {"_file_mode"}
_STORE_DATASET_LEGACY_OPTIONAL_FIELDS = frozenset(
    {
        "_unsafe_pickle_payloads",
        "_manifest_cache",
        "_resource_state",
        "_resources",
        "_reader_lock",
        "_reader_pid",
    }
)
_STORE_DATASET_LEGACY_REQUIRED_FIELDS = (
    _STORE_DATASET_PICKLE_V1_FIELDS
    - _STORE_DATASET_LEGACY_OPTIONAL_FIELDS
    - {"_resources"}
)

# Legacy-v0 pickles written before payload grouping moved out of this module
# refer to this private class path. Keep it resolvable during v0 migration.
_PayloadGroupCache = PayloadGroupCache


@dataclass
class _DatasetResourceState:
    closed: bool = False
    metadata: MetadataCatalog | None = None


class _ReaderLock:
    """Per-reader lock that is recreated after pickle or process fork."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def __enter__(self) -> None:
        acquire(self._lock)

    def __exit__(self, *_args: object) -> None:
        self._lock.release()

    def __getstate__(self) -> dict[str, object]:
        return {}

    def __setstate__(self, _state: object) -> None:
        self.__init__()


@dataclass(frozen=True)
class StoreDataset(MapStyleABC):
    root: Path
    manifest: DatasetManifest
    samples: SampleManifestSequence
    views: StoreViews
    _file_lease: StoreFilesLease | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    _payloads: PayloadCache = field(
        default_factory=PayloadCache,
        compare=False,
        repr=False,
    )
    _unsafe_pickle_payloads: bool = field(default=False, compare=False, repr=False)
    _file_mode: FileMode = field(default="bytes", compare=False, repr=False)
    _cache_permissions: WritePermissions | None = field(
        default=None,
        compare=False,
        repr=False,
    )
    _payload_group_cache: PayloadGroupCache = field(
        default_factory=PayloadGroupCache,
        compare=False,
        repr=False,
    )
    _manifest_cache: ManifestParquetCache = field(
        default_factory=ManifestParquetCache,
        compare=False,
        repr=False,
    )
    _resource_state: _DatasetResourceState = field(
        default_factory=_DatasetResourceState,
        compare=False,
        repr=False,
    )
    _resources: ResourceStack = field(
        default_factory=ResourceStack,
        compare=False,
        repr=False,
    )
    _reader_lock: _ReaderLock = field(
        default_factory=_ReaderLock,
        compare=False,
        repr=False,
    )
    _reader_pid: int = field(
        default_factory=os.getpid,
        compare=False,
        repr=False,
    )

    @property
    def metadata(self) -> Metadata:
        with self._reader_lock_for_current_process():
            self._ensure_open()
            cached = self._resource_state.metadata
            if cached is not None:
                return cached
            root = self.root / "metadata"
            if not root.exists():
                raise NotImplementedError(
                    "This store has no mmap metadata; write it with explicit "
                    "metadata_fields and metadata_fn. No payload fallback is performed."
                )
            binding = read_json(root / "store.json")
            stat = (self.root / "samples.parquet").stat()
            if stat_fingerprint(stat) != self.samples._fingerprint:
                raise ValueError(
                    "Store sample snapshot changed before metadata was opened."
                )
            expected = {
                "version": 1,
                "dataset_id": self.manifest.dataset_id,
                "count": self.manifest.sample_count,
                "samples_size": stat.st_size,
                "samples_mtime_ns": stat.st_mtime_ns,
            }
            if binding != expected:
                raise ValueError(
                    "Store metadata no longer matches its sample manifest; rebuild explicitly."
                )
            reader = MetadataCatalog(root)
            if not reader.sealed or len(reader) != len(self.samples):
                reader.close()
                raise ValueError(
                    "Store metadata must cover the complete sealed sample range."
                )
            self._resource_state.metadata = reader
            return reader

    @property
    def spec(self) -> Spec:
        """Describe this canonical store through the physical-source contract."""

        return Spec(
            source=Source.STORE,
            path=str(self.root),
            split=self.manifest.split,
        )

    @property
    def selected_store_views(
        self,
    ) -> tuple[tuple[item.Role, item.Modality, item.View], ...]:
        """Return the published views selected when this reader was opened."""

        return tuple(self.views)

    def __len__(self) -> int:
        with self._reader_lock_for_current_process():
            self._ensure_open()
            return len(self.samples)

    def __getitem__(self, index: int) -> item.Sample:
        with self._reader_lock_for_current_process():
            self._ensure_open()
            normalized = _store_index(index, len(self))
            sample = self.samples[normalized]
            return _sample_for_entry(self, sample.sample_index, sample)

    def __getitems__(self, indexes: Sequence[int]) -> list[item.Sample]:
        """Read a batch in payload-local order and restore caller order.

        PyTorch passes sampler batches through ``__getitems__`` when available.
        Sorting the physical indexes avoids repeatedly evicting Parquet row groups
        and tar shard handles under random sampling. Duplicate indexes are decoded
        once per batch and the requested order is preserved exactly.
        """

        with self._reader_lock_for_current_process():
            self._ensure_open()
            normalized = tuple(_store_index(index, len(self)) for index in indexes)
            if not normalized:
                return []
            ordered = sorted(set(normalized))
            samples = {
                index: _sample_for_entry(self, index, self.samples[index])
                for index in ordered
            }
            return [samples[index] for index in normalized]

    def sample_id(self, index: int) -> str:
        """Return the stable lineage identity for one logical store row."""

        with self._reader_lock_for_current_process():
            self._ensure_open()
            return self.samples[_store_index(index, len(self))].sample_id

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        """Return one ordered lineage batch while reading row groups in order."""

        with self._reader_lock_for_current_process():
            self._ensure_open()
            length = len(self.samples)
            normalized = tuple(_store_index(index, length) for index in indexes)
            resolved = {
                index: self.samples[index].sample_id
                for index in sorted(set(normalized))
            }
            return tuple(resolved[index] for index in normalized)

    def universe_id(self) -> str | None:
        """Return a derived-universe identity shared with its online facade."""

        with self._reader_lock_for_current_process():
            self._ensure_open()
            return materialized_universe_id(
                self.manifest.dataset_id,
                self.manifest.split,
                self.manifest.provenance,
                len(self.samples),
                self.views,
            )

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        with self._reader_lock_for_current_process():
            self._ensure_open()
            sample_count = planned_shuffle_length(len(self.samples))
            # A zero-length planning prefix has no groups to produce.  Return
            # before touching payload sidecars or manifest readers so callers
            # can probe an empty rank without an otherwise unbounded scan.
            if sample_count == 0:
                return
            if not shuffle:
                # Derive shard-local groups incrementally from the manifests.
                # Reading the persisted sidecar here would parse a whole JSON
                # document before the first batch; returning one giant range
                # would make batching cross payload shards.
                indexes = iter_sequential_payload_groups(
                    self.root,
                    self.samples,
                    self.views,
                    sample_count,
                )
            elif payload_groups_sidecar_is_large(self.root):
                # A large v2 sidecar is still one JSON document, but its
                # groups array can be consumed incrementally.  Keep the
                # existing eager/cache path for small plans so their exact
                # validation and deterministic behavior remain unchanged.
                indexes = (
                    group.indexes()
                    for group in iter_payload_groups_from_sidecar(
                        self.root,
                        len(self.samples),
                        self.views,
                        prefix=(
                            None if sample_count == len(self.samples) else sample_count
                        ),
                    )
                )
            else:
                groups = payload_groups(
                    self.root,
                    self.samples,
                    self.views,
                    self._payload_group_cache,
                )
                if sample_count != len(self.samples):
                    groups = prefix_payload_groups(groups, sample_count)
                # Keep the payload-group plan lazy. Expanding every arithmetic
                # progression into a tuple here makes a first shuffled batch
                # wait for an O(N) Python allocation even though the persisted
                # sidecar already provides a streaming locality plan.
                indexes = (group.indexes() for bucket in groups for group in bucket)
        yield from rank_local_index_shuffle_groups(
            indexes,
            shuffle=shuffle,
            sample_count=sample_count,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    @property
    def closed(self) -> bool:
        with self._reader_lock_for_current_process():
            return self._resource_state.closed

    def close(self) -> None:
        with self._reader_lock_for_current_process():
            if self._resource_state.closed:
                return
            self._resource_state.closed = True
            errors: list[Exception] = []
            for resource in (
                self._resource_state.metadata,
                self._payloads,
                self._manifest_cache,
                self._file_lease,
                self._resources,
            ):
                if resource is None:
                    continue
                try:
                    resource.close()
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]

    def __enter__(self) -> StoreDataset:
        with self._reader_lock_for_current_process():
            self._ensure_open()
            return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        with self._reader_lock_for_current_process():
            return {
                "pickle_schema_version": STORE_DATASET_PICKLE_VERSION,
                "root": self.root,
                "manifest": self.manifest,
                "samples": self.samples,
                "views": self.views,
                "_file_lease": self._file_lease,
                "_payloads": self._payloads,
                "_unsafe_pickle_payloads": self._unsafe_pickle_payloads,
                "_file_mode": self._file_mode,
                "_payload_group_cache": self._payload_group_cache,
                "_manifest_cache": self._manifest_cache,
                "_resource_state": self._resource_state,
                "_resources": self._resources,
                "_cache_permissions": self._cache_permissions,
            }

    def __setstate__(self, state: object) -> None:
        version, values = _store_dataset_pickle_state(state)
        if version == 0:
            values = _migrate_store_dataset_pickle_v0(values)
        elif version == 1:
            values = _migrate_store_dataset_pickle_v1(values)
        elif version == 2:
            values = _migrate_store_dataset_pickle_v2(values)
        elif version == 3:
            values = _migrate_store_dataset_pickle_v3(values)
        else:
            validate_pickle_fields(
                values,
                kind="StoreDataset",
                required=_STORE_DATASET_PICKLE_FIELDS,
            )
        _validate_store_dataset_pickle_state(values)
        attributes = cast(dict[str, Any], self.__dict__)
        attributes["_reader_lock"] = _ReaderLock()
        attributes["_reader_pid"] = os.getpid()
        attributes.update(values)
        self.views.bind_manifest_cache(self._manifest_cache)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _ensure_open(self) -> None:
        if self._resource_state.closed:
            raise RuntimeError("StoreDataset is closed.")
        self._resources.ensure_active()

    def _reader_lock_for_current_process(self) -> _ReaderLock:
        pid = os.getpid()
        if self._reader_pid != pid:
            attributes = cast(dict[str, Any], self.__dict__)
            attributes["_reader_lock"] = _ReaderLock()
            attributes["_reader_pid"] = pid
        return self._reader_lock


def _migrate_store_dataset_pickle_v0(
    state: dict[str, Any],
) -> dict[str, Any]:
    validate_pickle_fields(
        state,
        kind="StoreDataset",
        required=_STORE_DATASET_LEGACY_REQUIRED_FIELDS,
        optional=_STORE_DATASET_LEGACY_OPTIONAL_FIELDS,
    )
    values = dict(state)
    values.setdefault("_unsafe_pickle_payloads", False)
    values.setdefault("_file_mode", "path")
    values.setdefault("_manifest_cache", ManifestParquetCache())
    values.setdefault("_resource_state", _DatasetResourceState())
    values.setdefault("_resources", ResourceStack())
    values.setdefault("_cache_permissions", None)
    values.pop("_reader_lock", None)
    values.pop("_reader_pid", None)
    return values


def _migrate_store_dataset_pickle_v1(
    state: dict[str, Any],
) -> dict[str, Any]:
    validate_pickle_fields(
        state,
        kind="StoreDataset",
        required=_STORE_DATASET_PICKLE_V1_FIELDS - {"_resources"},
        optional={"_resources"},
    )
    return {
        **state,
        "_file_mode": "path",
        "_resources": ResourceStack(),
        "_cache_permissions": None,
    }


def _migrate_store_dataset_pickle_v2(
    state: dict[str, Any],
) -> dict[str, Any]:
    validate_pickle_fields(
        state,
        kind="StoreDataset",
        required=_STORE_DATASET_PICKLE_V2_FIELDS - {"_resources"},
        optional={"_resources"},
    )
    return {
        **state,
        "_resources": ResourceStack(),
        "_cache_permissions": None,
    }


def _migrate_store_dataset_pickle_v3(
    state: dict[str, Any],
) -> dict[str, Any]:
    validate_pickle_fields(
        state,
        kind="StoreDataset",
        required=_STORE_DATASET_PICKLE_V3_FIELDS,
    )
    return {**state, "_cache_permissions": None}


def _store_dataset_pickle_state(state: object) -> tuple[int, dict[str, Any]]:
    if (
        isinstance(state, dict)
        and type(state.get("pickle_schema_version")) is int
        and state.get("pickle_schema_version") in {1, 2, 3}
    ):
        version = cast(int, state["pickle_schema_version"])
        values = dict(state)
        values.pop("pickle_schema_version")
        return version, values
    legacy, values = decode_pickle_state(
        state,
        kind="StoreDataset",
        current_version=STORE_DATASET_PICKLE_VERSION,
    )
    return (0 if legacy else STORE_DATASET_PICKLE_VERSION), values


def _validate_store_dataset_pickle_state(state: Mapping[str, Any]) -> None:
    expected = {
        "root": Path,
        "manifest": DatasetManifest,
        "samples": SampleManifestSequence,
        "views": StoreViews,
        "_payloads": PayloadCache,
        "_payload_group_cache": PayloadGroupCache,
        "_manifest_cache": ManifestParquetCache,
        "_resource_state": _DatasetResourceState,
        "_resources": ResourceStack,
    }
    for name, field_type in expected.items():
        if not isinstance(state[name], field_type):
            raise TypeError(
                f"StoreDataset pickle field {name!r} must be a {field_type.__name__}."
            )
    file_lease = state["_file_lease"]
    if file_lease is not None and not isinstance(file_lease, StoreFilesLease):
        raise TypeError(
            "StoreDataset pickle field '_file_lease' must be a StoreFilesLease or None."
        )
    if type(state["_unsafe_pickle_payloads"]) is not bool:
        raise TypeError(
            "StoreDataset pickle field '_unsafe_pickle_payloads' must be a boolean."
        )
    _validate_file_mode(state["_file_mode"])
    cache_permissions = validate_permissions(state["_cache_permissions"])
    if type(state["_resource_state"].closed) is not bool:
        raise TypeError("StoreDataset pickle resource closed state must be a boolean.")
    root = state["root"]
    samples = state["samples"]
    views = state["views"]
    manifest = state["manifest"]
    file_lease = state["_file_lease"]
    if samples.root != root or views.root != root:
        raise ValueError("StoreDataset pickle roots must match.")
    if views.samples is not samples:
        raise ValueError("StoreDataset pickle views must reference its samples.")
    if len(samples) != manifest.sample_count:
        raise ValueError("StoreDataset pickle sample count must match its manifest.")
    if file_lease is not None and file_lease.root != root:
        raise ValueError("StoreDataset pickle file lease root must match.")
    if file_lease is not None and file_lease.cache_permissions != cache_permissions:
        raise ValueError("StoreDataset pickle file lease cache permissions must match.")


def read_store_dataset(
    root: str | Path,
    views: Iterable[tuple[item.Role, item.Modality, item.View]] | None = None,
    *,
    preload: bool = False,
    legacy_policy: str = "reject",
    unsafe_pickle_payloads: bool = False,
    file_mode: FileMode = "bytes",
    max_cached_groups: int = 2,
    cache_permissions: WritePermissions | None = None,
) -> StoreDataset:
    permissions = validate_permissions(cache_permissions)
    with use_permissions(permissions):
        return _read_store_dataset(
            root,
            views,
            preload=preload,
            legacy_policy=legacy_policy,
            unsafe_pickle_payloads=unsafe_pickle_payloads,
            file_mode=file_mode,
            max_cached_groups=max_cached_groups,
            cache_permissions=permissions,
        )


def _read_store_dataset(
    root: str | Path,
    views: Iterable[tuple[item.Role, item.Modality, item.View]] | None,
    *,
    preload: bool,
    legacy_policy: str,
    unsafe_pickle_payloads: bool,
    file_mode: FileMode,
    max_cached_groups: int,
    cache_permissions: WritePermissions | None,
) -> StoreDataset:
    if type(unsafe_pickle_payloads) is not bool:
        raise TypeError("unsafe_pickle_payloads must be a boolean.")
    file_mode = _validate_file_mode(file_mode)
    if isinstance(max_cached_groups, bool) or not isinstance(max_cached_groups, int):
        raise TypeError("max_cached_groups must be an integer.")
    if max_cached_groups <= 0:
        raise ValueError("max_cached_groups must be positive.")
    root = Path(root).expanduser().resolve()
    _validate_dataset_root(root)
    manifest = read_store_manifest(root, legacy_policy=legacy_policy)
    manifest_cache = ManifestParquetCache()
    try:
        samples_path = samples_parquet_path(root)
        fingerprint = stat_fingerprint(samples_path.stat())
        actual_sample_count, row_groups = sample_manifest_layout(
            root,
            cache=manifest_cache,
        )
        if actual_sample_count != manifest.sample_count:
            raise ValueError(
                "sample manifest row count must match dataset.json sample_count."
            )
        # Opening a store only needs the Parquet layout and schema.  Full
        # sample-index/ID validation is an explicit ``preload`` operation so a
        # first sample or DataLoader worker never scans the complete manifest.
        if preload:
            _validate_sample_manifest_index(
                root,
                manifest.sample_count,
                fingerprint,
                cache=manifest_cache,
                persistent=cache_permissions is not None,
            )
        if stat_fingerprint(samples_path.stat()) != fingerprint:
            raise ValueError("Sample manifest changed while opening store.")
        samples = SampleManifestSequence(
            root,
            count=manifest.sample_count,
            row_groups=row_groups,
            fingerprint=fingerprint,
            max_cached_groups=max_cached_groups,
            manifest_cache=manifest_cache,
        )

        selected_views = _select_views(_discover_views(root), views)
        store_views = StoreViews(
            root,
            samples,
            selected_views,
            manifest_cache=manifest_cache,
            max_cached_groups=max_cached_groups,
        )
        if preload:
            store_views.preload()
        file_lease = (
            lease_store_files(root, cache_permissions=cache_permissions)
            if file_mode == "path"
            and any(
                modality is item.Modality.AUDIO and key == item.AudioView.FILE
                for _role, modality, key in selected_views
            )
            else None
        )
        return StoreDataset(
            root=root,
            manifest=manifest,
            samples=samples,
            views=store_views,
            _file_lease=file_lease,
            _manifest_cache=manifest_cache,
            _unsafe_pickle_payloads=unsafe_pickle_payloads,
            _file_mode=file_mode,
            _cache_permissions=cache_permissions,
        )
    except Exception:
        manifest_cache.close()
        raise


def _select_views(
    available: tuple[tuple[item.Role, item.Modality, item.View], ...],
    requested: Iterable[tuple[item.Role, item.Modality, item.View]] | None,
) -> tuple[tuple[item.Role, item.Modality, item.View], ...]:
    if requested is None:
        return available
    selected = tuple(requested)
    available_set = frozenset(available)
    seen: set[tuple[item.Role, item.Modality, item.View]] = set()
    for view in selected:
        _validate_view_ref(view)
        if view in seen:
            raise ValueError(f"Duplicate requested store view: {view_path(view)}.")
        if view not in available_set:
            raise KeyError(f"Store dataset does not contain view {view_path(view)}.")
        seen.add(view)
    return selected


def _validate_sample_manifest_index(
    root: Path,
    sample_count: int,
    fingerprint: _StatFingerprint,
    *,
    cache: ManifestParquetCache | None = None,
    persistent: bool = False,
) -> None:
    if not persistent:
        key = (str(root), sample_count, fingerprint)
        if key in _VALIDATED_SAMPLE_INDEXES:
            return
        _validate_sample_manifest_index_locked(
            root,
            sample_count,
            fingerprint,
            cache=cache,
            marker=None,
        )
        _VALIDATED_SAMPLE_INDEXES.add(key)
        return
    marker = _sample_index_validation_path(root, sample_count, fingerprint)
    with FileLock(
        marker.with_name(f".{marker.name}.lock"),
        wait_timeout=3600.0,
    ):
        _validate_sample_manifest_index_locked(
            root,
            sample_count,
            fingerprint,
            cache=cache,
            marker=marker,
        )


def _validate_sample_manifest_index_locked(
    root: Path,
    sample_count: int,
    fingerprint: _StatFingerprint,
    *,
    cache: ManifestParquetCache | None,
    marker: Path | None,
) -> None:
    path = samples_parquet_path(root)
    if marker is not None and marker.is_file():
        return

    sample_ids: set[str] | None = (
        set() if sample_count <= _SAMPLE_ID_SET_LIMIT else None
    )
    temporary: tempfile.TemporaryDirectory[str] | None = None
    connection: sqlite3.Connection | None = None
    if sample_ids is None:
        temporary = tempfile.TemporaryDirectory(prefix="anydataset-sample-index-")
        connection = sqlite3.connect(Path(temporary.name) / "ids.sqlite")
        connection.execute("CREATE TABLE sample_ids (sample_id TEXT PRIMARY KEY)")
    count = 0
    try:
        active_cache = manifest_parquet_cache() if cache is None else cache
        with active_cache.activate():
            for index, (sample_index, sample_id) in enumerate(
                read_sample_manifest_index(root)
            ):
                if sample_index != index:
                    raise ValueError(
                        f"Sample manifest row {index} has sample_index {sample_index}."
                    )
                if sample_ids is not None:
                    if sample_id in sample_ids:
                        raise ValueError(f"Duplicate sample_id {sample_id!r}.")
                    sample_ids.add(sample_id)
                else:
                    if connection is None:
                        raise RuntimeError("sample id validation database is missing.")
                    try:
                        connection.execute(
                            "INSERT INTO sample_ids(sample_id) VALUES (?)",
                            (sample_id,),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"Duplicate sample_id {sample_id!r}.") from exc
                count += 1
                if connection is not None and count % 8192 == 0:
                    connection.commit()
    finally:
        if connection is not None:
            connection.commit()
            connection.close()
        if temporary is not None:
            temporary.cleanup()
    if count != sample_count:
        raise ValueError(
            "sample manifest row count must match dataset.json sample_count."
        )
    if stat_fingerprint(path.stat()) != fingerprint:
        raise ValueError("Sample manifest changed while validating index.")
    if marker is not None:
        atomic_write_bytes(marker, b"valid\n")


def _sample_index_validation_path(
    root: Path,
    sample_count: int,
    fingerprint: _StatFingerprint,
) -> Path:
    validation_id = hashlib.sha256(
        "\0".join(
            (
                str(_SAMPLE_INDEX_VALIDATION_VERSION),
                str(sample_count),
                *(str(value) for value in fingerprint),
            )
        ).encode("utf-8")
    ).hexdigest()
    return (
        anydataset_home()
        / "cache"
        / "store-validation"
        / store_id(root)
        / f"{validation_id}.ready"
    )


def _validate_view_ref(view: tuple[item.Role, item.Modality, item.View]) -> None:
    if not isinstance(view, tuple) or len(view) != 3:
        raise TypeError("store views must be (Role, Modality, View) tuples.")
    role, modality, key = view
    if not isinstance(role, item.Role):
        raise TypeError("store view role must be a Role.")
    if not isinstance(modality, item.Modality):
        raise TypeError("store view modality must be a Modality.")
    if not isinstance(key, (item.AudioView, item.ImageView, item.TextView)):
        raise TypeError("store view key must be a View.")


def _sample_for_entry(
    dataset: StoreDataset,
    index: int,
    sample: SampleManifestEntry,
) -> item.Sample:
    result: dict[tuple[item.Role, item.Modality], item.Item] = {}
    for sample_ref, item_entry in sample.items:
        views: dict[Any, Any] = {}
        for view_entry, view in dataset.views.for_ref(sample_ref):
            entry = view.entries_by_index[index]
            if entry is None:
                raise ValueError(
                    f"View {view_path(view_entry)} is missing sample_index {index}."
                )
            views[view_entry[2]] = _view_value(dataset, view, entry)
        result[sample_ref] = _item_from_entry(sample_ref, item_entry, views)
    return result


def _store_index(index: int, length: int) -> int:
    if isinstance(index, bool) or not isinstance(index, int):
        raise TypeError("store dataset index must be an integer.")
    if index < 0:
        index += length
    if index < 0 or index >= length:
        raise IndexError("store dataset index out of range.")
    return index


def _item_from_entry(
    sample_ref: tuple[item.Role, item.Modality],
    meta: Mapping[str, Any] | None,
    views: Mapping[Any, Any],
) -> item.Item:
    _, modality = sample_ref
    meta = {} if meta is None else dict(meta)
    converted = _enum_keys(meta, modality.meta_type())
    if modality is item.Modality.TEXT:
        lang = converted.get(item.TextMeta.LANG)
        if lang is not None:
            converted[item.TextMeta.LANG] = remap_lang(lang)
    return modality.item(views=views, meta=converted)


def _view_value(
    dataset: StoreDataset,
    view: StoreView,
    entry: ViewManifestEntry,
) -> Any:
    if view.view[1] is item.Modality.AUDIO and view.view[2] == item.AudioView.FILE:
        if dataset._file_mode == "path":
            return str(_cached_file_payload(dataset, entry, view))
        data = read_payload_bytes(
            dataset.root,
            view.view,
            entry,
            cache=dataset._payloads,
        )
        return item.FileBytes(data, Path(entry.key).suffix or ".bin")

    return dataset._payloads.read_value(
        dataset.root,
        view.view,
        entry,
        unsafe_pickle=dataset._unsafe_pickle_payloads,
    )


def _cached_file_payload(
    dataset: StoreDataset,
    entry: ViewManifestEntry,
    view: StoreView,
) -> Path:
    lease = dataset._file_lease
    if lease is None or not lease.active:
        raise RuntimeError("Store FILE view reader does not hold a cache lease.")
    target = payload_path(
        dataset.root,
        view.view,
        entry,
        cache_path=lease.cache_path,
    )
    with use_permissions(dataset._cache_permissions):
        if not target.is_file():
            data = read_payload_bytes(
                dataset.root, view.view, entry, cache=dataset._payloads
            )
            if (
                payload_path(
                    dataset.root,
                    view.view,
                    entry,
                    cache_path=lease.cache_path,
                )
                != target
            ):
                raise ValueError("View shard changed while caching file payload.")
            # Extracted FILE payloads are disposable cache entries. Atomic rename
            # prevents torn reads; syncing every sample only adds storage latency.
            atomic_write_bytes(target, data, durable=False)
    return target


def _enum_keys(values: Mapping[str, Any], enum_type):
    converted = {}
    for key, value in values.items():
        converted[enum_type(key)] = value
    return converted


def _validate_file_mode(value: object) -> FileMode:
    if not isinstance(value, str):
        raise TypeError("file_mode must be a string.")
    if value not in {"path", "bytes"}:
        raise ValueError("file_mode must be 'path' or 'bytes'.")
    return cast(FileMode, value)
