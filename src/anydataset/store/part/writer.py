from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Union

from ..._io.atomic import replace_dir
from ..._io.permissions import touch
from ..._io.timing import iterate, measure
from ..._runtime.sharding import validate_shard
from ..._validation import optional_positive_int, positive_int, validate_path_segment
from ...types.item import Modality, Role, Sample, View
from ...dataset.metadata import Column, Field, Key, Row
from .._metadata_capture import Capture, sync_tree, validate_capture
from .._refs import view_path
from ..config import DEFAULT_MAX_SHARD_BYTES, DEFAULT_MAX_SHARD_SAMPLES
from .sample_write import (
    explicit_views,
    inherited_sample_id,
    inherited_sample_ids,
    sample_id,
    sample_id_prefix,
    sample_manifest_entry,
    sample_view_refs,
    sample_view_value,
    validate_sample,
    validate_view_sets,
    UniqueSampleIds,
)
from ..jsonio import write_json
from ..manifest.schema import (
    DatasetManifest,
    STORE_SCHEMA_VERSION,
    dataset_manifest_dict,
    normalize_provenance,
)
from ..manifest.io import sample_manifest_writer
from ..paths import dataset_json_path, dataset_ready_path
from .viewwriter import ViewWriter

SampleRecord = Union[tuple[int, Sample], tuple[int, str, Sample]]


def write_sample_records(
    root: Path,
    samples: Iterable[SampleRecord],
    *,
    dataset_id: str,
    split: str | None,
    views: tuple[tuple[Role, Modality, View], ...] | None,
    max_shard_samples: int,
    max_shard_bytes: int | None = None,
    provenance: Mapping[str, str],
    shard_prefix: str = "",
    metadata_fields: tuple[Field, ...] | None = None,
    metadata_fn: Callable[[Sample], Row] | None = None,
    metadata_block_samples: int = 8192,
    metadata_columns: Mapping[Key, Column] | None = None,
) -> tuple[int, tuple[tuple[Role, Modality, View], ...]]:
    if metadata_columns is None:
        validate_capture(metadata_fields, metadata_fn)
    capture = None
    if metadata_fields is not None:
        capture = Capture(
            root, metadata_fields, metadata_fn, metadata_block_samples, metadata_columns
        )
    sinks: dict[tuple[Role, Modality, View], ViewWriter] = {}
    sample_views: dict[tuple[Role, Modality], frozenset[View]] = {}
    with measure("sample_manifest_open"):
        sample_manifest = sample_manifest_writer(root)
    sample_count = 0
    previous_index: int | None = None
    prefix = sample_id_prefix(dataset_id)

    sample_ids = UniqueSampleIds(root)
    try:
        for record in iterate(samples):
            sample_index, source_sample_id, sample = _sample_record(record)
            if previous_index is not None and sample_index <= previous_index:
                raise ValueError("Materialized sample indexes must be increasing.")
            previous_index = sample_index
            if not isinstance(sample, Mapping):
                raise TypeError("Store writers expect Sample mappings.")
            current_sample_id = (
                sample_id(prefix, sample_index)
                if source_sample_id is None
                else source_sample_id
            )
            sample_ids.add(current_sample_id)
            validate_sample(sample)
            if capture is not None:
                capture.add(sample)
            selected = views if views is not None else sample_view_refs(sample)
            if not selected:
                raise ValueError(f"Sample {current_sample_id} has no views.")
            if views is None:
                validate_view_sets(sample, sample_views, current_sample_id)
            with measure("sample_manifest_write"):
                sample_manifest.write(
                    sample_manifest_entry(sample, current_sample_id, sample_index)
                )
            sample_count += 1
            for view in selected:
                try:
                    value = sample_view_value(sample, view)
                except KeyError as exc:
                    raise KeyError(
                        f"Sample {current_sample_id} is missing view {view_path(view)}."
                    ) from exc
                sink = sinks.get(view)
                if sink is None:
                    sink = ViewWriter(
                        root=root,
                        view=view,
                        max_shard_samples=max_shard_samples,
                        max_shard_bytes=max_shard_bytes,
                        shard_prefix=shard_prefix,
                    )
                    sinks[view] = sink
                sink.write(sample_index, value)

        manifest = DatasetManifest(
            dataset_id=dataset_id,
            schema_version=STORE_SCHEMA_VERSION,
            split=split,
            sample_count=sample_count,
            provenance=provenance,
        )
        with measure("dataset_manifest"):
            write_json(dataset_json_path(root), dataset_manifest_dict(manifest))
        with measure("sample_manifest_close"):
            sample_manifest.close()
        for sink in sinks.values():
            sink.close()
        if capture is not None:
            capture.finish(dataset_id, sample_count)
        return sample_count, tuple(sinks)
    except Exception:
        sample_manifest.abort()
        for sink in sinks.values():
            sink.abort()
        raise
    finally:
        sample_ids.close()
        if capture is not None:
            capture.close()


def write_dataset_part(
    root: Path,
    samples: Iterable[SampleRecord],
    *,
    dataset_id: str,
    split: str | None,
    views: tuple[tuple[Role, Modality, View], ...] | None,
    max_shard_samples: int,
    max_shard_bytes: int | None = None,
    provenance: Mapping[str, str],
    shard_id: int,
    num_shards: int,
    shard_prefix: str,
    metadata_fields: tuple[Field, ...] | None = None,
    metadata_fn: Callable[[Sample], Row] | None = None,
    metadata_block_samples: int = 8192,
    metadata_columns: Mapping[Key, Column] | None = None,
) -> tuple[int, tuple[tuple[Role, Modality, View], ...]]:
    result = write_sample_records(
        root,
        samples,
        dataset_id=dataset_id,
        split=split,
        views=views,
        max_shard_samples=max_shard_samples,
        max_shard_bytes=max_shard_bytes,
        provenance=provenance,
        shard_prefix=shard_prefix,
        metadata_fields=metadata_fields,
        metadata_fn=metadata_fn,
        metadata_block_samples=metadata_block_samples,
        metadata_columns=metadata_columns,
    )
    sample_count, _written_views = result
    write_json(
        part_json_path(root),
        {
            "dataset_id": dataset_id,
            "split": split,
            "num_shards": num_shards,
            "shard_id": shard_id,
            "sample_count": sample_count,
        },
    )
    return result


@dataclass
class DatasetPartWriter:
    output_dir: str | Path
    dataset_id: str
    shard_id: int
    num_shards: int
    split: str | None = None
    views: tuple[tuple[Role, Modality, View], ...] | None = None
    max_shard_samples: int = DEFAULT_MAX_SHARD_SAMPLES
    max_shard_bytes: int | None = DEFAULT_MAX_SHARD_BYTES
    shard_prefix: str | None = None
    provenance: Mapping[str, str] | None = None
    metadata_fields: tuple[Field, ...] | None = None
    metadata_fn: Callable[[Sample], Row] | None = None
    metadata_block_samples: int = 8192

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        validate_shard(self.num_shards, self.shard_id)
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

    def write(self, samples: Iterable[SampleRecord]) -> Path:
        return replace_dir(
            self.output_dir, lambda tmp: self._write_to_tmp(tmp, samples)
        )

    def _write_to_tmp(self, root: Path, samples: Iterable[SampleRecord]) -> Path:
        provenance = self.provenance
        if provenance is None:
            raise RuntimeError("part writer provenance was not initialized.")
        write_dataset_part(
            root,
            samples,
            dataset_id=self.dataset_id,
            split=self.split,
            views=self.views,
            max_shard_samples=self.max_shard_samples,
            max_shard_bytes=self.max_shard_bytes,
            provenance=provenance,
            metadata_fields=self.metadata_fields,
            metadata_fn=self.metadata_fn,
            metadata_block_samples=self.metadata_block_samples,
            shard_id=self.shard_id,
            num_shards=self.num_shards,
            shard_prefix=self._shard_prefix(),
        )
        touch(dataset_ready_path(root))
        if self.metadata_fields is not None:
            sync_tree(root)
        return root

    def _shard_prefix(self) -> str:
        if self.shard_prefix is not None:
            return self.shard_prefix
        return f"part-{self.shard_id:05d}-"


@dataclass
class DatasetFragmentWriter:
    output_dir: str | Path
    dataset_id: str
    fragment_id: str
    split: str | None = None
    max_shard_samples: int = DEFAULT_MAX_SHARD_SAMPLES
    max_shard_bytes: int | None = DEFAULT_MAX_SHARD_BYTES
    provenance: Mapping[str, str] | None = None
    metadata_fields: tuple[Field, ...] | None = None
    metadata_fn: Callable[[Sample], Row] | None = None
    metadata_block_samples: int = 8192
    metadata_columns: Mapping[Key, Column] | None = None

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        validate_path_segment("fragment_id", self.fragment_id)
        self.max_shard_samples = positive_int(
            "max_shard_samples",
            self.max_shard_samples,
        )
        self.max_shard_bytes = optional_positive_int(
            "max_shard_bytes",
            self.max_shard_bytes,
        )
        self.provenance = normalize_provenance(self.provenance)

    def write(self, samples: Sequence[SampleRecord]) -> Path:
        if not samples:
            raise ValueError("DatasetFragmentWriter.write requires samples.")
        ordered = tuple(sorted(samples, key=_sample_record_index))
        indexes = tuple(_sample_record_index(record) for record in ordered)
        if len(set(indexes)) != len(indexes):
            raise ValueError("Dataset fragment sample indexes must be unique.")
        return replace_dir(
            self.output_dir,
            lambda tmp: self._write_to_tmp(tmp, ordered, indexes),
        )

    def _write_to_tmp(
        self,
        root: Path,
        samples: tuple[SampleRecord, ...],
        indexes: tuple[int, ...],
    ) -> Path:
        provenance = self.provenance
        if provenance is None:
            raise RuntimeError("fragment writer provenance was not initialized.")
        write_dataset_part(
            root,
            samples,
            dataset_id=self.dataset_id,
            split=self.split,
            views=None,
            max_shard_samples=self.max_shard_samples,
            max_shard_bytes=self.max_shard_bytes,
            provenance=provenance,
            metadata_fields=self.metadata_fields,
            metadata_fn=self.metadata_fn,
            metadata_block_samples=self.metadata_block_samples,
            metadata_columns=self.metadata_columns,
            shard_id=0,
            num_shards=1,
            shard_prefix=f"fragment-{self.fragment_id}-",
        )
        write_json(
            fragment_json_path(root),
            {
                "dataset_id": self.dataset_id,
                "split": self.split,
                "fragment_id": self.fragment_id,
                "sample_count": len(indexes),
                "sample_indexes": list(indexes),
            },
        )
        touch(dataset_ready_path(root))
        if self.metadata_fields is not None:
            sync_tree(root)
        return root


def part_json_path(root: str | Path) -> Path:
    return Path(root) / "part.json"


def fragment_json_path(root: str | Path) -> Path:
    return Path(root) / "fragment.json"


def sample_record(
    source: object,
    sample_index: int,
    sample: Sample,
) -> SampleRecord:
    source_sample_id = inherited_sample_id(source, sample_index)
    if source_sample_id is None:
        return sample_index, sample
    return sample_index, source_sample_id, sample


def sample_records(
    source: object,
    samples: Sequence[tuple[int, Sample]],
) -> tuple[SampleRecord, ...]:
    """Attach inherited lineage to one ordered materializer output batch."""

    indexes = tuple(index for index, _sample in samples)
    source_ids = inherited_sample_ids(source, indexes)
    output: list[SampleRecord] = []
    for (index, sample), source_id in zip(samples, source_ids, strict=True):
        if source_id is None:
            output.append((index, sample))
        else:
            output.append((index, source_id, sample))
    return tuple(output)


def _sample_record(record: SampleRecord) -> tuple[int, str | None, Sample]:
    if len(record) == 2:
        sample_index, sample = record
        return sample_index, None, sample
    sample_index, source_sample_id, sample = record
    if not isinstance(source_sample_id, str) or not source_sample_id:
        raise ValueError("Stable sample IDs must be non-empty strings.")
    return sample_index, source_sample_id, sample


def _sample_record_index(record: SampleRecord) -> int:
    return record[0]
