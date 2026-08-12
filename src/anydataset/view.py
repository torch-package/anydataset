from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, Union

from .dataset.collate import SchemaBatch
from .types.item import AudioView, ImageView, Reference, Role, Sample, TextView, View

ViewT = TypeVar("ViewT", bound=View)

ViewMap = Union[
    Mapping[AudioView, Any],
    Mapping[ImageView, Any],
    Mapping[TextView, Any],
]


ViewTransform = Callable[[Mapping[ViewT, Any]], Any]
BatchOutput = Union[Sequence[Any], Mapping[Reference, Sequence[Any]]]
BatchViewTransform = Callable[[SchemaBatch], BatchOutput]
ModalityTransform = Callable[[Mapping[View, Any]], Any]
BatchModalityTransform = Callable[[SchemaBatch], BatchOutput]


class ViewProvider(Protocol[ViewT]):
    output: ViewT

    def __call__(self, views: Mapping[ViewT, Any]) -> Any: ...


class BatchViewProvider(Protocol[ViewT]):
    output: ViewT

    def __call__(self, views: Mapping[ViewT, Any]) -> Any: ...

    def call_batch(self, batch: SchemaBatch) -> BatchOutput: ...


class ModalityProvider(Protocol[ViewT]):
    output: ViewT
    reference_role: Role | None

    def __call__(self, views: Mapping[View, Any]) -> Any: ...


class BatchModalityProvider(Protocol[ViewT]):
    output: ViewT
    reference_role: Role | None

    def __call__(self, views: Mapping[View, Any]) -> Any: ...

    def call_batch(self, batch: SchemaBatch) -> BatchOutput: ...


class SampleProvider(Protocol):
    def __call__(self, sample: Sample) -> Sample: ...


class BatchSampleProvider(SampleProvider, Protocol):
    def call_batch(self, samples: Sequence[Sample]) -> Sequence[Sample]: ...


Provider = Union[
    ViewProvider[AudioView],
    ViewProvider[ImageView],
    ViewProvider[TextView],
]


@dataclass
class FunctionViewProvider(Generic[ViewT]):
    output: ViewT
    transform_fn: ViewTransform[ViewT]
    batch_transform_fn: BatchViewTransform | None = None

    def __post_init__(self) -> None:
        if not callable(self.transform_fn):
            raise TypeError("transform_fn must be callable.")
        if self.batch_transform_fn is not None and not callable(
            self.batch_transform_fn
        ):
            raise TypeError("batch_transform_fn must be callable.")

    def __call__(self, views: Mapping[ViewT, Any]) -> Any:
        return self.transform_fn(views)

    def call_batch(self, batch: SchemaBatch) -> BatchOutput:
        if self.batch_transform_fn is None:
            raise TypeError("batch_transform_fn is not configured.")
        return self.batch_transform_fn(batch)


@dataclass
class FunctionModalityProvider(Generic[ViewT]):
    output: ViewT
    transform_fn: ModalityTransform
    batch_transform_fn: BatchModalityTransform | None = None

    def __post_init__(self) -> None:
        if not callable(self.transform_fn):
            raise TypeError("transform_fn must be callable.")
        if self.batch_transform_fn is not None and not callable(
            self.batch_transform_fn
        ):
            raise TypeError("batch_transform_fn must be callable.")

    def __call__(self, views: Mapping[View, Any]) -> Any:
        return self.transform_fn(views)

    def call_batch(self, batch: SchemaBatch) -> BatchOutput:
        if self.batch_transform_fn is None:
            raise TypeError("batch_transform_fn is not configured.")
        return self.batch_transform_fn(batch)
