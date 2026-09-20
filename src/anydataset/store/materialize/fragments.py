from __future__ import annotations

from types import TracebackType

import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from collections import deque
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Protocol

from ...dataset.metadata import Column, Field, Key, Row
from .._metadata_capture import inheritance
from ..._runtime.parallel import StartMethod
from ..._runtime.oom import is_oom_error
from ..._runtime.logging import write_warning
from ..part.sample_write import inherited_sample_id
from ..._runtime.performance import PipelineWorkerStats
from ..._runtime.progress import Progress, ProgressWriter, put_progress
from ..._runtime.resume import index_batch_id
from ..._runtime.write_pipeline import BackgroundWriteSink
from ..._validation import non_negative_int
from ..._io.permissions import use_permissions
from ...permissions import WritePermissions
from ...types.item import Modality, Role, Sample, View
from .batch import validate_batch_outputs
from .types import MaterializerProvider
from ..part.writer import DatasetFragmentWriter, SampleRecord, sample_records


ProgressSink = ProgressWriter[Progress]


class FragmentStrategy(Protocol):
    def uses_batch_provider(self, provider: MaterializerProvider) -> bool: ...

    def materialize_sample(
        self,
        sample: Sample,
        provider: MaterializerProvider,
    ) -> Sample: ...

    def materialize_batch(
        self,
        samples: Sequence[Sample],
        provider: MaterializerProvider,
        *,
        worker_id: int,
        performance: PipelineWorkerStats | None,
    ) -> Iterator[Sample]: ...


@dataclass(frozen=True)
class FragmentBatchConfig:
    dataset_id: str
    split: str | None
    provenance: Mapping[str, str]
    max_shard_samples: int
    max_shard_bytes: int | None
    fragment_samples: int
    write_workers: int
    write_prefetch: int | None
    writer_start_method: StartMethod
    metadata_fields: tuple[Field, ...] | None = None
    metadata_fn: Callable[[Sample], Row] | None = None
    metadata_block_samples: int = 8192
    inherit_metadata: bool = True
    metadata_replaced_views: tuple[tuple[Role, Modality, View], ...] = ()
    permissions: WritePermissions | None = None


@dataclass
class FragmentOutputSink:
    """Persist already materialized samples into resumable immutable fragments."""

    config: FragmentBatchConfig
    fragments_dir: Path
    completed: Collection[int]
    progress: ProgressSink | None = None
    worker_id: int = 0
    expected: int | None = None
    sample_identity: object | None = field(default=None, repr=False)
    performance: PipelineWorkerStats | None = field(default=None, repr=False)
    on_fragment_complete: Callable[[tuple[int, ...]], None] | None = field(
        default=None,
        repr=False,
    )
    deduplicate: bool = field(default=True, repr=False)
    _pending_outputs: deque[SampleRecord] = field(
        init=False,
        repr=False,
        default_factory=deque,
    )
    _reserved_indexes: set[int] = field(
        init=False,
        repr=False,
        default_factory=set,
    )
    _background: BackgroundWriteSink[FragmentWriteJob] = field(
        init=False,
        repr=False,
    )
    _closed: bool = field(init=False, repr=False, default=False)

    def __post_init__(self) -> None:
        self.fragments_dir = Path(self.fragments_dir)
        if self.expected is not None:
            self.expected = non_negative_int("expected", self.expected)
        self._background = BackgroundWriteSink(
            write_fragment,
            workers=self.config.write_workers,
            max_pending=self.config.write_prefetch,
            start_method=self.config.writer_start_method,
            on_submit=self._on_write_submit,
            on_complete=self._on_write_complete,
            on_backpressure=self._on_write_backpressure,
            on_wait=self._on_write_wait,
        )

    def _on_write_submit(self, _job: FragmentWriteJob, pending: int) -> None:
        if self.performance is not None:
            self.performance.record_writer_submit(pending)
        put_stage_progress(
            self.progress,
            worker_id=self.worker_id,
            stage="writer",
            pending=pending,
        )

    def _on_write_backpressure(self, elapsed: float) -> None:
        if self.performance is not None:
            self.performance.record_writer_backpressure(elapsed)

    def _on_write_wait(self, elapsed: float) -> None:
        if self.performance is not None:
            self.performance.record_writer_wait(elapsed)

    def __enter__(self) -> FragmentOutputSink:
        self._background.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc_type is None:
            self.close()
            return
        self.abort()

    def submit(self, outputs: Sequence[tuple[int, Sample]]) -> None:
        self._background.raise_if_failed()
        if self._closed:
            raise RuntimeError("fragment output sink is already closed.")
        for index, _sample in outputs:
            self._validate_index(index)
        accepted: list[tuple[int, Sample]]
        accepted_indexes: set[int] = set()
        if self.deduplicate:
            accepted = []
            for index, sample in outputs:
                if index in self.completed or index in self._reserved_indexes:
                    continue
                if index in accepted_indexes:
                    continue
                accepted_indexes.add(index)
                accepted.append((index, sample))
        else:
            accepted = [
                (index, sample)
                for index, sample in outputs
                if index not in self.completed
            ]
        if not accepted:
            return
        identity_start = time.perf_counter()
        records = sample_records(self.sample_identity, accepted)
        if self.performance is not None:
            self.performance.record_identity(
                len(records),
                time.perf_counter() - identity_start,
            )
        if self.deduplicate:
            self._reserved_indexes.update(accepted_indexes)
        for record in records:
            self._pending_outputs.append(record)
        while len(self._pending_outputs) >= self.config.fragment_samples:
            self._submit_pending(self.config.fragment_samples)

    def flush(self) -> None:
        if self._closed:
            self._background.flush()
            return
        error: BaseException | None = None
        try:
            if self._pending_outputs:
                self._submit_pending(len(self._pending_outputs))
        except BaseException as exc:
            error = exc
        try:
            self._background.flush()
        except BaseException:
            raise
        if error is not None:
            raise error

    def close(self) -> None:
        if self._closed:
            self._background.close()
            return
        try:
            if self._pending_outputs:
                self._submit_pending(len(self._pending_outputs))
        finally:
            try:
                self._background.close()
            finally:
                self._closed = True

    def abort(self) -> None:
        if self._closed:
            return
        self._pending_outputs.clear()
        self._background.abort()
        self._closed = True

    def _submit_pending(self, count: int) -> None:
        pending = tuple(islice(self._pending_outputs, count))
        samples = tuple(sorted(pending, key=lambda item: item[0]))
        indexes = tuple(record[0] for record in samples)
        fields, parent = inheritance(
            self.sample_identity,
            self.config.metadata_fields,
            self.config.inherit_metadata,
            self.config.metadata_replaced_views,
        )
        inherited = None if parent is None else dict(parent.read_many(indexes))
        job = FragmentWriteJob(
            fragments_dir=self.fragments_dir,
            dataset_id=self.config.dataset_id,
            split=self.config.split,
            provenance=self.config.provenance,
            max_shard_samples=self.config.max_shard_samples,
            max_shard_bytes=self.config.max_shard_bytes,
            indexes=indexes,
            samples=samples,
            metadata_fields=fields,
            metadata_columns=inherited,
            metadata_fn=self.config.metadata_fn,
            metadata_block_samples=self.config.metadata_block_samples,
            permissions=self.config.permissions,
        )
        self._background.submit(job)
        for _ in range(count):
            self._pending_outputs.popleft()

    def _validate_index(self, index: int) -> None:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("Materialized sample indexes must be integers.")
        if index < 0 or (self.expected is not None and index >= self.expected):
            raise ValueError(f"Materialized sample index is outside dataset: {index}.")

    def _on_write_complete(
        self,
        job: FragmentWriteJob,
        pending: int,
        elapsed: float,
    ) -> None:
        put_stage_progress(
            self.progress,
            worker_id=self.worker_id,
            stage="writer",
            samples=len(job.samples),
            elapsed=elapsed,
            pending=pending,
        )
        if self.performance is not None:
            self.performance.record_writer_complete(len(job.samples), pending, elapsed)
        if self.on_fragment_complete is not None:
            self.on_fragment_complete(job.indexes)


@dataclass
class FragmentBatchWriter:
    strategy: FragmentStrategy
    config: FragmentBatchConfig
    fragments_dir: Path
    completed: Collection[int]
    provider: MaterializerProvider
    sample_identity: object | None = field(default=None, repr=False)
    progress: ProgressSink | None = None
    worker_id: int = 0
    performance: PipelineWorkerStats | None = field(default=None, repr=False)
    on_fragment_complete: Callable[[tuple[int, ...]], None] | None = field(
        default=None,
        repr=False,
    )

    def __post_init__(self) -> None:
        self._submitted_indexes: set[int] = set()

    def write(self, batches: Iterable[Sequence[tuple[int, Sample]]]) -> None:
        with self._output_sink() as sink:
            read_start = time.perf_counter()
            for batch in batches:
                self._record_read(batch, read_start)
                pending = self._pending_batch(batch)
                if not pending:
                    read_start = time.perf_counter()
                    continue
                outputs = self._materialized_batch(pending)
                postprocess_start = time.perf_counter()
                try:
                    sink.submit(outputs)
                finally:
                    if self.performance is not None:
                        self.performance.record_postprocess(
                            len(outputs),
                            time.perf_counter() - postprocess_start,
                        )
                read_start = time.perf_counter()

    def _pending_batch(
        self,
        batch: Sequence[tuple[int, Sample]],
    ) -> tuple[tuple[int, Sample], ...]:
        pending: list[tuple[int, Sample]] = []
        previous: int | None = None
        for index, sample in batch:
            if previous is not None:
                if index <= previous:
                    raise ValueError(
                        "Materializer sample indexes must be in increasing order "
                        "within each batch."
                    )
            previous = index
            if index in self.completed:
                continue
            if index in self._submitted_indexes:
                raise ValueError(
                    "Materializer sample indexes must be unique within a run."
                )
            pending.append((index, sample))
        self._submitted_indexes.update(index for index, _sample in pending)
        return tuple(pending)

    def _record_read(
        self,
        batch: Sequence[tuple[int, Sample]],
        read_start: float,
    ) -> None:
        put_stage_progress(
            self.progress,
            worker_id=self.worker_id,
            stage="reader",
            samples=len(batch),
            elapsed=(read_elapsed := time.perf_counter() - read_start),
        )
        if self.performance is not None:
            self.performance.record_loader(len(batch), read_elapsed)

    def _materialized_batch(
        self,
        batch: Sequence[tuple[int, Sample]],
    ) -> tuple[tuple[int, Sample], ...]:
        provider_start = time.perf_counter()
        outputs = self._materialized_indexed_batch(batch)
        provider_elapsed = time.perf_counter() - provider_start
        if self.performance is not None:
            self.performance.processed_samples += len(outputs)
            self.performance.selected_samples += len(outputs)
            self.performance.record_outputs(tuple(sample for _index, sample in outputs))
        put_stage_progress(
            self.progress,
            worker_id=self.worker_id,
            stage="provider",
            samples=len(outputs),
            elapsed=provider_elapsed,
        )
        return outputs

    def _materialized_indexed_batch(
        self,
        batch: Sequence[tuple[int, Sample]],
    ) -> tuple[tuple[int, Sample], ...]:
        if not self.strategy.uses_batch_provider(self.provider):
            indexed_outputs: list[tuple[int, Sample]] = []
            for index, sample in batch:
                started = time.perf_counter()
                try:
                    output = self.strategy.materialize_sample(sample, self.provider)
                except Exception as exc:
                    self._report_oom(index, exc)
                    raise
                finally:
                    if self.performance is not None:
                        self.performance.record_scalar_operations(
                            1,
                            time.perf_counter() - started,
                        )
                indexed_outputs.append((index, output))
            return tuple(indexed_outputs)

        indexes = tuple(index for index, _sample in batch)
        samples = tuple(sample for _index, sample in batch)
        materialized: list[Sample] = []
        try:
            for output in self.strategy.materialize_batch(
                samples,
                self.provider,
                worker_id=self.worker_id,
                performance=self.performance,
            ):
                materialized.append(output)
        except Exception as exc:
            # The ordered OOM splitter yields all successful left branches;
            # the next position is the singleton that exhausted recovery.
            if len(materialized) < len(indexes):
                self._report_oom(indexes[len(materialized)], exc)
            raise
        validate_batch_outputs(materialized, len(samples))
        return tuple(zip(indexes, materialized, strict=True))

    def _report_oom(self, index: int, exc: Exception) -> None:
        if not is_oom_error(exc):
            return
        sample_id: str | None = None
        try:
            sample_id = inherited_sample_id(self.sample_identity, index)
        except Exception as identity_error:
            exc.add_note(
                f"Could not resolve sample ID: {type(identity_error).__name__}."
            )
        message = (
            f"Materializer singleton OOM: sample_index={index}, sample_id={sample_id!r}, "
            f"worker={self.worker_id}, stage=provider, staging_dir={self.fragments_dir}. "
            "No sample was skipped. Durable fragments/segments remain resumable; "
            "rerun the same binding and identity after resolving memory pressure."
        )
        exc.add_note(message)
        try:
            write_warning(
                "materializer",
                message,
                event="materializer_singleton_oom",
                fields={
                    "sample_index": index,
                    "sample_id": sample_id,
                    "worker": self.worker_id,
                    "stage": "provider",
                    "provider": type(self.provider).__name__,
                    "staging_dir": str(self.fragments_dir),
                },
            )
        except Exception as log_error:
            exc.add_note(f"OOM diagnostic logging failed: {type(log_error).__name__}.")

    def _output_sink(self) -> FragmentOutputSink:
        return FragmentOutputSink(
            config=self.config,
            fragments_dir=self.fragments_dir,
            completed=self.completed,
            sample_identity=self.sample_identity,
            progress=self.progress,
            worker_id=self.worker_id,
            performance=self.performance,
            on_fragment_complete=self.on_fragment_complete,
            deduplicate=False,
        )


@dataclass(frozen=True)
class FragmentWriteJob:
    fragments_dir: Path
    dataset_id: str
    split: str | None
    provenance: Mapping[str, str]
    max_shard_samples: int
    max_shard_bytes: int | None
    indexes: tuple[int, ...]
    samples: tuple[SampleRecord, ...]
    permissions: WritePermissions | None
    metadata_fields: tuple[Field, ...] | None = None
    metadata_fn: Callable[[Sample], Row] | None = None
    metadata_block_samples: int = 8192
    metadata_columns: Mapping[Key, Column] | None = None


def write_fragment(job: FragmentWriteJob) -> None:
    with use_permissions(job.permissions):
        fragment_id = index_batch_id(job.indexes)
        DatasetFragmentWriter(
            job.fragments_dir / fragment_id,
            dataset_id=job.dataset_id,
            split=job.split,
            fragment_id=fragment_id,
            provenance=job.provenance,
            max_shard_samples=job.max_shard_samples,
            max_shard_bytes=job.max_shard_bytes,
            metadata_fields=job.metadata_fields,
            metadata_fn=job.metadata_fn,
            metadata_block_samples=job.metadata_block_samples,
            metadata_columns=job.metadata_columns,
        ).write(job.samples)


def put_stage_progress(
    progress: ProgressSink | None,
    *,
    worker_id: int,
    stage: str,
    samples: int = 0,
    elapsed: float | None = None,
    pending: int | None = None,
) -> None:
    if progress is None:
        return
    put_progress(
        progress,
        Progress(
            worker_id,
            samples,
            False,
            None,
            stage=stage,
            elapsed=elapsed,
            pending=pending,
        ),
    )
