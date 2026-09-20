"""Public single-process and parallel writer for canonical sample stores."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


from .._io.atomic import replace_dir
from .._io.permissions import touch, use_permissions, validate_permissions
from .._io.timing import collect, measure
from ..permissions import WritePermissions
from ..dataset.metadata import Field, Row
from .._validation import non_negative_int, optional_positive_int, positive_int
from ._pickle_state import decode_pickle_state, validate_pickle_fields
from .part.dispatch import DatasetFactory, ordered_sample_records, write_dataset_parts
from ..types.item import Modality, Role, Sample, View
from .config import DEFAULT_MAX_SHARD_BYTES, DEFAULT_MAX_SHARD_SAMPLES
from .part.writer import write_sample_records
from .payload.groups import write_payload_groups
from .part.sample_write import explicit_views
from .manifest.schema import normalize_provenance
from .paths import dataset_ready_path
from ._metadata_capture import sync_tree, validate_capture

DATASET_WRITER_PICKLE_VERSION = 3
LOG = logging.getLogger(__name__)

_DATASET_WRITER_PICKLE_FIELDS = frozenset(
    {
        "output_dir",
        "dataset_id",
        "split",
        "views",
        "max_shard_samples",
        "max_shard_bytes",
        "provenance",
        "num_shards",
        "num_workers",
        "prefetch_factor",
        "permissions",
    }
)
_DATASET_WRITER_PICKLE_V2_FIELDS = _DATASET_WRITER_PICKLE_FIELDS - {"permissions"}
_DATASET_WRITER_PICKLE_V1_FIELDS = _DATASET_WRITER_PICKLE_V2_FIELDS - {
    "max_shard_bytes"
}
_DATASET_WRITER_LEGACY_REQUIRED_FIELDS = frozenset(
    {"output_dir", "dataset_id", "split", "views", "max_shard_samples"}
)
_DATASET_WRITER_LEGACY_OPTIONAL_FIELDS = (
    _DATASET_WRITER_PICKLE_V1_FIELDS - _DATASET_WRITER_LEGACY_REQUIRED_FIELDS
)


@dataclass
class DatasetWriter:
    output_dir: str | Path
    dataset_id: str | None = None
    split: str | None = None
    views: tuple[tuple[Role, Modality, View], ...] | None = None
    max_shard_samples: int = DEFAULT_MAX_SHARD_SAMPLES
    max_shard_bytes: int | None = DEFAULT_MAX_SHARD_BYTES
    provenance: Mapping[str, str] | None = None
    num_shards: int = 1
    num_workers: int = 0
    prefetch_factor: int | None = None
    permissions: WritePermissions | None = None

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.dataset_id is None:
            self.dataset_id = self.output_dir.expanduser().name or "dataset"
        self.views = explicit_views(self.views)
        self.max_shard_samples = positive_int(
            "max_shard_samples",
            self.max_shard_samples,
        )
        self.max_shard_bytes = optional_positive_int(
            "max_shard_bytes",
            self.max_shard_bytes,
        )
        self.provenance = normalize_provenance(self.provenance)
        self.num_shards = positive_int("num_shards", self.num_shards)
        self.num_workers = non_negative_int("num_workers", self.num_workers)
        self.prefetch_factor = optional_positive_int(
            "prefetch_factor",
            self.prefetch_factor,
        )
        self.permissions = validate_permissions(self.permissions)

    def __getstate__(self) -> dict[str, Any]:
        return {
            "pickle_schema_version": DATASET_WRITER_PICKLE_VERSION,
            "output_dir": self.output_dir,
            "dataset_id": self.dataset_id,
            "split": self.split,
            "views": self.views,
            "max_shard_samples": self.max_shard_samples,
            "max_shard_bytes": self.max_shard_bytes,
            "provenance": self.provenance,
            "num_shards": self.num_shards,
            "num_workers": self.num_workers,
            "prefetch_factor": self.prefetch_factor,
            "permissions": self.permissions,
        }

    def __setstate__(self, state: object) -> None:
        version, values = _dataset_writer_pickle_state(state)
        if version == 0:
            values = _migrate_dataset_writer_pickle_v0(values)
        elif version == 1:
            values = _migrate_dataset_writer_pickle_v1(values)
        elif version == 2:
            values = _migrate_dataset_writer_pickle_v2(values)
        else:
            validate_pickle_fields(
                values,
                kind="DatasetWriter",
                required=_DATASET_WRITER_PICKLE_FIELDS,
            )
        _validate_dataset_writer_pickle_state(values)
        restored = DatasetWriter(
            output_dir=values["output_dir"],
            dataset_id=values["dataset_id"],
            split=values["split"],
            views=values["views"],
            max_shard_samples=values["max_shard_samples"],
            max_shard_bytes=values["max_shard_bytes"],
            provenance=values["provenance"],
            num_shards=values["num_shards"],
            num_workers=values["num_workers"],
            prefetch_factor=values["prefetch_factor"],
            permissions=values["permissions"],
        )
        self.__dict__.clear()
        self.__dict__.update(restored.__dict__)

    def write(
        self,
        samples: Iterable[Sample] | None = None,
        *,
        dataset_factory: DatasetFactory | None = None,
        profile: bool = False,
        metadata_fields: Sequence[Field] | None = None,
        metadata_fn: Callable[[Sample], Row] | None = None,
        metadata_block_samples: int = 8192,
    ) -> Path:
        """Write a store; optionally log aggregate synchronous wall timings.

        Profiling is supported for num_shards=1, num_workers=0 only. It does
        not change artifacts, pickle state or durability, and logs no payloads.

        metadata_fields + metadata_fn capture immutable facts in this same
        sample traversal, including parallel parts. The callback returns
        a row of declared numeric/string/list values, never a cost. Metadata
        block capacity is independent of payload shard capacity. This path
        atomically publishes a complete store, not a live materialization.

        Parallel indexed sources claim contiguous max_shard_samples blocks;
        num_shards controls worker concurrency, not sample-stride ownership.
        Native iterable shards are raw-repacked in sample order at commit.
        """
        if not isinstance(profile, bool):
            raise TypeError("profile must be a bool.")
        if profile and (self.num_shards != 1 or self.num_workers != 0):
            raise ValueError("writer profiling requires num_shards=1, num_workers=0.")
        validate_capture(metadata_fields, metadata_fn)
        if metadata_fields is not None:
            metadata_fields = tuple(metadata_fields)
        metadata_block_samples = positive_int(
            "metadata_block_samples", metadata_block_samples
        )
        error_type: str | None = None
        timing = None
        try:
            with collect(profile) as timing:
                with measure("write"), use_permissions(self.permissions):
                    if metadata_fields is not None and metadata_fn is not None:
                        result = self._write_metadata(
                            samples,
                            dataset_factory=dataset_factory,
                            fields=metadata_fields,
                            extract=metadata_fn,
                            capacity=metadata_block_samples,
                        )
                    else:
                        result = self._write(samples, dataset_factory=dataset_factory)
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        finally:
            if timing is not None:
                # Diagnostics must not replace a write failure or turn an
                # already published store into an apparent failed write.
                try:
                    LOG.info(
                        "writer timing: %s",
                        json.dumps(
                            {
                                "dataset_id": self.dataset_id,
                                "status": "ok" if error_type is None else "error",
                                "error_type": error_type,
                                "complete": timing.complete,
                                "spans": timing.report(),
                            },
                            sort_keys=True,
                        ),
                    )
                except Exception:
                    pass
        return result

    def _write_metadata(
        self,
        samples: Iterable[Sample] | None,
        *,
        dataset_factory: DatasetFactory | None,
        fields: tuple[Field, ...],
        extract: Callable[[Sample], Row],
        capacity: int,
    ) -> Path:
        if (samples is None) == (dataset_factory is None):
            raise TypeError("write requires exactly one of samples or dataset_factory.")
        dataset_id, provenance = self._metadata()
        if self.num_shards != 1 or self.num_workers != 0:
            if dataset_factory is None:
                raise TypeError(
                    "dataset_factory is required for parallel metadata capture."
                )
            return write_dataset_parts(
                self.output_dir,
                dataset_id=dataset_id,
                split=self.split,
                views=self.views,
                max_shard_samples=self.max_shard_samples,
                max_shard_bytes=self.max_shard_bytes,
                num_shards=self.num_shards,
                num_workers=self.num_workers,
                prefetch_factor=self.prefetch_factor,
                provenance=provenance,
                dataset_factory=dataset_factory,
                permissions=self.permissions,
                metadata_fields=fields,
                metadata_fn=extract,
                metadata_block_samples=capacity,
            )
        source = samples if dataset_factory is None else dataset_factory()

        def write(root: Path) -> None:
            count, views = write_sample_records(
                root,
                ordered_sample_records(source),
                dataset_id=dataset_id,
                split=self.split,
                views=self.views,
                max_shard_samples=self.max_shard_samples,
                max_shard_bytes=self.max_shard_bytes,
                provenance=provenance,
                metadata_fields=fields,
                metadata_fn=extract,
                metadata_block_samples=capacity,
            )
            write_payload_groups(root, views, count)
            touch(dataset_ready_path(root))
            sync_tree(root)

        return replace_dir(self.output_dir, write)

    def _write(
        self,
        samples: Iterable[Sample] | None,
        *,
        dataset_factory: DatasetFactory | None,
    ) -> Path:
        if dataset_factory is None:
            if samples is None:
                raise TypeError("write requires samples or dataset_factory.")
            if self.num_shards > 1 or self.num_workers > 0:
                raise TypeError(
                    "dataset_factory is required when num_shards or num_workers "
                    "is greater than one."
                )
            return self._write_single(samples)

        if samples is not None:
            raise TypeError(
                "write accepts either samples or dataset_factory, not both."
            )
        if self.num_shards == 1 and self.num_workers == 0:
            with measure("source_factory"):
                source = dataset_factory()
            return self._write_single(source)
        dataset_id, provenance = self._metadata()
        return write_dataset_parts(
            self.output_dir,
            dataset_id=dataset_id,
            split=self.split,
            views=self.views,
            max_shard_samples=self.max_shard_samples,
            max_shard_bytes=self.max_shard_bytes,
            num_shards=self.num_shards,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            provenance=provenance,
            dataset_factory=dataset_factory,
            permissions=self.permissions,
        )

    def _write_single(self, samples: Any) -> Path:
        return replace_dir(
            self.output_dir,
            lambda tmp: self._write_to_tmp(tmp, samples),
        )

    def _write_to_tmp(self, root: Path, samples: Any) -> Path:
        dataset_id, provenance = self._metadata()
        with measure("records"):
            sample_count, written_views = write_sample_records(
                root,
                ordered_sample_records(samples),
                dataset_id=dataset_id,
                split=self.split,
                views=self.views,
                max_shard_samples=self.max_shard_samples,
                max_shard_bytes=self.max_shard_bytes,
                provenance=provenance,
            )
        with measure("payload_groups"):
            write_payload_groups(root, written_views, sample_count)
        with measure("dataset_ready"):
            touch(dataset_ready_path(root))
        return root

    def _metadata(self) -> tuple[str, Mapping[str, str]]:
        if self.dataset_id is None or self.provenance is None:
            raise RuntimeError("writer metadata was not initialized.")
        return self.dataset_id, self.provenance


def _migrate_dataset_writer_pickle_v0(
    state: dict[str, Any],
) -> dict[str, Any]:
    validate_pickle_fields(
        state,
        kind="DatasetWriter",
        required=_DATASET_WRITER_LEGACY_REQUIRED_FIELDS,
        optional=_DATASET_WRITER_LEGACY_OPTIONAL_FIELDS,
    )
    values = dict(state)
    values.setdefault("provenance", None)
    values.setdefault("num_shards", 1)
    values.setdefault("num_workers", 0)
    values.setdefault("prefetch_factor", None)
    values.setdefault("max_shard_bytes", None)
    values.setdefault("permissions", None)
    return values


def _migrate_dataset_writer_pickle_v1(
    state: dict[str, Any],
) -> dict[str, Any]:
    validate_pickle_fields(
        state,
        kind="DatasetWriter",
        required=_DATASET_WRITER_PICKLE_V1_FIELDS,
    )
    return {**state, "max_shard_bytes": None, "permissions": None}


def _migrate_dataset_writer_pickle_v2(
    state: dict[str, Any],
) -> dict[str, Any]:
    validate_pickle_fields(
        state,
        kind="DatasetWriter",
        required=_DATASET_WRITER_PICKLE_V2_FIELDS,
    )
    return {**state, "permissions": None}


def _dataset_writer_pickle_state(state: object) -> tuple[int, dict[str, Any]]:
    if (
        isinstance(state, dict)
        and type(state.get("pickle_schema_version")) is int
        and state.get("pickle_schema_version") in {1, 2}
    ):
        values = dict(state)
        version = values.pop("pickle_schema_version")
        return version, values
    legacy, values = decode_pickle_state(
        state,
        kind="DatasetWriter",
        current_version=DATASET_WRITER_PICKLE_VERSION,
    )
    return (0 if legacy else DATASET_WRITER_PICKLE_VERSION), values


def _validate_dataset_writer_pickle_state(
    state: Mapping[str, Any],
) -> None:
    output_dir = state["output_dir"]
    if not isinstance(output_dir, (str, Path)):
        raise TypeError(
            "DatasetWriter pickle field 'output_dir' must be a string or Path."
        )
    dataset_id = state["dataset_id"]
    if dataset_id is not None and not isinstance(dataset_id, str):
        raise TypeError(
            "DatasetWriter pickle field 'dataset_id' must be a string or None."
        )
    split = state["split"]
    if split is not None and not isinstance(split, str):
        raise TypeError("DatasetWriter pickle field 'split' must be a string or None.")
