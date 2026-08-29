from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from .._runtime.devices import Devices
from .._io.permissions import validate_permissions
from ..dataset.abc import AnyDataset, MapStyleABC
from ..dataset.view import SelectionView, live_selection
from ..permissions import WritePermissions
from ..runtime import Runtime
from ._rule import normalized_labels, selection_id
from .types import FilterFactory, FilterLabel

if TYPE_CHECKING:
    from .decision import DecisionSource, DecisionView

_DEFAULT_RUNTIME = Runtime()
_MAX_BLOCKING_APPLY_SAMPLES = 4096
_FILTER_RULE_PICKLE_FIELDS = frozenset(
    {"_content_id", "_factory", "_name", "_rule_id", "_version"}
)


class FilterRule:
    """Immutable predicate identity and worker-safe predicate factory."""

    __slots__ = ("_content_id", "_factory", "_name", "_rule_id", "_version")

    def __init__(
        self,
        name: str,
        factory: FilterFactory,
        *,
        rule_id: str | None = None,
        version: str | None = None,
        content_id: str | None = None,
    ) -> None:
        validate_string("name", name)
        if not callable(factory):
            raise TypeError("factory must be callable.")
        if rule_id is not None:
            validate_string("rule_id", rule_id)
        if version is not None:
            validate_string("version", version)
        if content_id is not None:
            validate_string("content_id", content_id)
        self._name = name
        self._factory = factory
        self._rule_id = name if rule_id is None else rule_id
        self._version = version
        self._content_id = content_id

    def __repr__(self) -> str:
        fields = [f"name={self.name!r}", f"factory={self.factory!r}"]
        if self.rule_id != self.name:
            fields.append(f"rule_id={self.rule_id!r}")
        if self.version is not None:
            fields.append(f"version={self.version!r}")
        if self.content_id is not None:
            fields.append(f"content_id={self.content_id!r}")
        return f"FilterRule({', '.join(fields)})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FilterRule):
            return NotImplemented
        return (
            self.name == other.name
            and self.rule_id == other.rule_id
            and self.version == other.version
            and self.content_id == other.content_id
        )

    def __hash__(self) -> int:
        return hash((self.name, self.rule_id, self.version, self.content_id))

    def __setstate__(self, state: object) -> None:
        if not isinstance(state, tuple) or len(state) != 2:
            raise TypeError("invalid FilterRule pickle state.")
        namespace, slots = state
        if namespace is not None or not isinstance(slots, dict):
            raise TypeError("invalid FilterRule pickle state.")
        unknown = tuple(key for key in slots if key not in _FILTER_RULE_PICKLE_FIELDS)
        if unknown:
            raise ValueError(
                f"FilterRule pickle state has unknown fields: {unknown!r}."
            )
        try:
            name = slots["_name"]
            factory = slots["_factory"]
        except KeyError as exc:
            raise ValueError(
                "FilterRule pickle state is missing required fields."
            ) from exc
        self.__init__(
            name,
            factory,
            rule_id=slots.get("_rule_id"),
            version=slots.get("_version"),
            content_id=slots.get("_content_id"),
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def factory(self) -> FilterFactory:
        return self._factory

    @property
    def rule_id(self) -> str:
        return self._rule_id

    @property
    def version(self) -> str | None:
        return self._version

    @property
    def content_id(self) -> str | None:
        return self._content_id

    def selection_id(
        self,
        *,
        input_id: str,
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
    ) -> str:
        """Identify selected membership for use as a downstream input ID."""

        selected = ("accept",) if labels is None else normalized_labels(labels)
        return selection_id(
            self.name,
            self.rule_id,
            self.version,
            self.content_id,
            input_id=input_id,
            labels=selected,
        )

    def apply(
        self,
        *,
        dataset_factory: Callable[[], MapStyleABC],
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        input_id: str | None = None,
        metrics: bool = False,
        max_new_samples: int = 100_000,
        device: Devices = "auto",
        batch_size: int = 1,
        num_workers: int = 2,
        prefetch_factor: int | None = 4,
        commit_samples: int = 100_000,
        max_shard_samples: int | None = 1_000_000,
        write_workers: int = 1,
        write_prefetch: int | None = None,
        worker_timeout: float | None = None,
        runtime: Runtime = _DEFAULT_RUNTIME,
        permissions: WritePermissions | None = None,
        allow_scan: bool = False,
    ) -> SelectionView:
        """Produce the current universe completely and open its selection.

        The convenience path is bounded by default for large inputs.  Pass
        ``allow_scan=True`` when a synchronous complete scan is intentional;
        otherwise use ``bind(...).start()`` and ``open_live()`` for background
        incremental production.
        """

        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        if not allow_scan:
            candidate = dataset_factory()
            try:
                unprepared = _unprepared_anydataset(candidate)
                if unprepared is not None:
                    raise RuntimeError(
                        "FilterRule.apply() cannot probe an unprepared AnyDataset "
                        "without risking a full source preparation; "
                        "call prepare() first, pass allow_scan=True, or use "
                        "bind(...).start() for background production."
                    )
                sample_count = len(candidate)
            finally:
                # Factories may return a shared caller-owned dataset.  Do not
                # close it here; this probe only establishes the bounded gate.
                del candidate
            if sample_count > _MAX_BLOCKING_APPLY_SAMPLES:
                raise RuntimeError(
                    "FilterRule.apply() would synchronously scan "
                    f"{sample_count} samples; pass allow_scan=True for an "
                    "explicit full scan or use bind(...).start() with "
                    "open_live() for background production."
                )

        decisions = self.bind(
            dataset_factory=dataset_factory,
            labels=labels,
            input_id=input_id,
            metrics=metrics,
            max_new_samples=max_new_samples,
            permissions=permissions,
        )
        status = decisions.status(allow_scan=allow_scan)
        while status.completed_samples < status.total_samples:
            previous = status.completed_samples
            status = decisions.produce(
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor,
                commit_samples=commit_samples,
                max_shard_samples=max_shard_samples,
                write_workers=write_workers,
                write_prefetch=write_prefetch,
                worker_timeout=worker_timeout,
                runtime=runtime,
                allow_scan=allow_scan,
            )
            if (
                status.completed_samples < status.total_samples
                and status.completed_samples <= previous
            ):
                raise RuntimeError("filter decision production made no progress.")
        return decisions.open(allow_scan=allow_scan)

    def bind(
        self,
        *,
        dataset_factory: Callable[[], MapStyleABC],
        labels: FilterLabel | Sequence[FilterLabel] | None = None,
        input_id: str | None = None,
        metrics: bool = False,
        max_new_samples: int = 100_000,
        permissions: WritePermissions | None = None,
        source: DecisionSource | None = None,
    ) -> DecisionView:
        """Bind this rule to one complete decision universe."""

        from .decision import DecisionView

        selected = ("accept",) if labels is None else normalized_labels(labels)
        return DecisionView(
            rule=self,
            dataset_factory=dataset_factory,
            labels=selected,
            input_id=input_id,
            metrics=metrics,
            max_new_samples=max_new_samples,
            permissions=validate_permissions(permissions),
            source=source,
        )


def _unprepared_anydataset(value: object) -> AnyDataset | None:
    """Find a direct AnyDataset whose source preparation has not run."""

    if isinstance(value, AnyDataset):
        return value if value._dataset is None else None
    from ..dataset.index_view import OrderedIndexView
    from ..dataset.universe import DatasetUniverse

    if isinstance(value, DatasetUniverse):
        return _unprepared_anydataset(value.dataset)
    if isinstance(value, OrderedIndexView):
        return _unprepared_anydataset(value.dataset)
    if isinstance(value, SelectionView):
        return _unprepared_anydataset(value.universe.dataset)
    selected = live_selection(value)
    if selected is None:
        return None
    universe = getattr(selected, "universe", None)
    dataset = getattr(universe, "dataset", None)
    return _unprepared_anydataset(dataset)


def validate_string(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if value == "":
        raise ValueError(f"{name} must not be empty.")


__all__ = ["FilterRule"]
