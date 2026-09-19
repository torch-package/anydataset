"""Static and append-only selections over complete dataset universes.

Selections contain only membership decisions.  Payload transforms continue to
consume the complete ``DatasetUniverse``; fixed and growing selection views
apply ordered intersections only at the read boundary.
"""

from __future__ import annotations

import os
import time
import warnings
import operator
from bisect import bisect_left
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import Lock
from types import TracebackType
from typing import Any, Protocol, cast, runtime_checkable

from .._validation import optional_non_negative_float, positive_float
from ..types.item import Sample
from ._segment import GrowingSegmentPartitioned, SegmentPartitioned
from ._identity import IndexIdentity, SampleIdentity, resolve_sample_ids
from ._selection import selected_index_groups
from ._shuffle import active_shuffle_prefix, planned_shuffle_length, shuffle_prefix
from .abc import AnyDataset, DatasetGrowth, LiveMapStyleABC, MapStyleABC
from ._guards import require_prepared


_MAX_LINEAGE_REBASE_SCAN = 4096
# Computing a fixed selection's exact cardinality or index list can require a
# membership check for every row in the universe.  Keep that synchronous
# foreground path bounded; callers that intentionally own the O(N) work can
# opt in through ``SelectionView(..., allow_scan=True)``.
_MAX_SELECTION_SCAN = 4096


class DatasetUniverse(MapStyleABC):
    """A complete, stable map-style sample space."""

    __module__ = "anydataset.dataset.universe"
    __slots__ = ("_closed", "_dataset", "_index_identity", "_sample_identity")

    def __init__(
        self,
        dataset: MapStyleABC,
        *,
        sample_identity: SampleIdentity | None = None,
        index_identity: IndexIdentity | None = None,
    ) -> None:
        if not isinstance(dataset, MapStyleABC):
            raise TypeError("dataset must be a MapStyleABC.")
        resolved_sample_identity = sample_identity
        if resolved_sample_identity is None and isinstance(dataset, SampleIdentity):
            resolved_sample_identity = dataset
        if resolved_sample_identity is None:
            raise TypeError(
                "sample_identity is required when dataset does not provide sample_id()."
            )
        resolved_index_identity = index_identity
        if resolved_index_identity is None and isinstance(dataset, IndexIdentity):
            resolved_index_identity = dataset
        self._dataset = dataset
        self._sample_identity = resolved_sample_identity
        self._index_identity = resolved_index_identity
        self._closed = False

    @property
    def dataset(self) -> MapStyleABC:
        return self._dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        return self.dataset[_position(index, len(self))]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        raw = tuple(operator.index(index) for index in indexes)
        positions = raw
        if any(index < 0 for index in raw):
            length = len(self)
            positions = tuple(_position(index, length) for index in raw)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            return list(cast(Iterable[Sample], getitems(positions)))
        return [self.dataset[position] for position in positions]

    def sample_id(self, index: int) -> str:
        position = _position(index, len(self))
        value = self._sample_identity.sample_id(position)
        if not isinstance(value, str) or not value:
            raise ValueError("sample_id() must return a non-empty string.")
        return value

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        """Resolve positive positions without refreshing a growing universe."""

        raw = tuple(operator.index(index) for index in indexes)
        positions = raw
        if any(index < 0 for index in raw):
            length = len(self)
            positions = tuple(_position(index, length) for index in raw)
        return resolve_sample_ids(self._sample_identity, positions)

    def lookup_sample_ids(
        self,
        sample_ids: Sequence[str],
    ) -> Mapping[str, int] | None:
        """Delegate an optional bounded sample-ID index from the base dataset."""

        for name in (
            "lookup_sample_ids",
            "sample_id_lookup",
            "sample_id_positions",
            "lookup_sample_id_positions",
            "positions_for_sample_ids",
        ):
            method = getattr(self.dataset, name, None)
            if callable(method):
                result = method(sample_ids)
                return cast(Mapping[str, int] | None, result)
        for name in (
            "lookup_sample_id",
            "position_for_sample_id",
            "sample_id_to_position",
        ):
            method = getattr(self.dataset, name, None)
            if callable(method):
                positions: dict[str, int] = {}
                for sample_id in sample_ids:
                    try:
                        value = method(sample_id)
                    except KeyError:
                        continue
                    if value is not None:
                        positions[sample_id] = cast(int, value)
                return positions
        for name in (
            "sample_id_index",
            "sample_id_to_index",
            "_sample_id_index",
            "_sample_id_to_index",
        ):
            value = getattr(self.dataset, name, None)
            if isinstance(value, Mapping):
                return {
                    sample_id: cast(int, value[sample_id])
                    for sample_id in sample_ids
                    if sample_id in value
                }
            if callable(value):
                return cast(Mapping[str, int] | None, value())
        return None

    def global_index(self, index: int) -> int:
        position = _position(index, len(self))
        if self._index_identity is None:
            return position
        value = self._index_identity.global_index(position)
        if type(value) is not int:
            raise TypeError("global_index() must return an integer.")
        return value

    def universe_id(self) -> str | None:
        identity = getattr(self.dataset, "universe_id", None)
        if not callable(identity):
            return None
        value = identity()
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError("universe_id() must return a non-empty string or None.")
        return value

    def cost_row(self, index: int) -> Any:
        return self.dataset.cost_row(_position(index, len(self)))

    def refresh(self) -> DatasetGrowth | None:
        return self.dataset.refresh()

    def _planning_length(self) -> int:
        return self.dataset._planning_length()

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        method = getattr(self.dataset, "wait_until", None)
        if not callable(method):
            raise TypeError("universe dataset does not provide wait_until().")
        if timeout is None:
            method(count)
        else:
            method(count, timeout=timeout)

    @property
    def sealed(self) -> bool:
        value = getattr(self.dataset, "sealed", True)
        if type(value) is not bool:
            raise TypeError("universe dataset sealed must be a boolean when provided.")
        return value

    def select(
        self,
        selection: Selection,
        *,
        allow_scan: bool = False,
    ) -> SelectionView:
        """Create a selected view over this complete universe."""

        if not isinstance(selection, Selection):
            raise TypeError("selection must implement the Selection protocol.")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        if selection.universe is not self:
            raise ValueError("selection must belong to this universe.")
        return SelectionView(self, (selection,), allow_scan=allow_scan)

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        yield from self.dataset._shuffle(
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            num_replicas=num_replicas,
            rank=rank,
        )

    def close(self) -> None:
        if not self._claim_close():
            return
        close = getattr(self.dataset, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> DatasetUniverse:
        enter = getattr(self.dataset, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if not self._claim_close():
            return
        exit_method = getattr(self.dataset, "__exit__", None)
        if callable(exit_method):
            exit_method(exc_type, exc, traceback)
            return
        close = getattr(self.dataset, "close", None)
        if callable(close):
            close()

    def _claim_close(self) -> bool:
        if self._closed:
            return False
        self._closed = True
        return True


class UnknownDecisionError(RuntimeError):
    """A logical selection position depends on an unresolved decision."""

    def __init__(self, universe_index: int) -> None:
        self.universe_index = universe_index
        super().__init__(
            f"selection decision for universe index {universe_index} is unknown"
        )


@runtime_checkable
class Selection(Protocol):
    """Narrow membership/index contract shared with online selections."""

    @property
    def universe(self) -> DatasetUniverse: ...

    def contains(self, universe_index: int) -> bool | None: ...

    def selected_index(self, position: int) -> int: ...

    def __len__(self) -> int: ...

    def rebase(self, universe: DatasetUniverse) -> Selection: ...


@runtime_checkable
class IncrementalSelection(Selection, Protocol):
    """Selection with a non-blocking append-only resolved index prefix."""

    def resolved_length(self) -> int:
        """Return the number of currently indexable selected positions."""
        ...


@runtime_checkable
class _MaterializedSelection(Protocol):
    """An exact index snapshot whose owner enforces foreground scan bounds."""

    def _materialized_indices(
        self, *, allow_scan: bool, sample_count: int | None, cached_only: bool = False
    ) -> tuple[int, ...] | None: ...


@runtime_checkable
class _ResolvedSelection(Protocol):
    """Owner-controlled nonblocking queries over a bounded selection cache."""

    def _resolved_count(self, *, allow_scan: bool, sample_count: int) -> int: ...

    def _resolved_values(
        self, *, allow_scan: bool, sample_count: int
    ) -> tuple[int, ...]: ...


@runtime_checkable
class _IndexedDecisionSelection(Protocol):
    """Membership backed by an ordinal index rather than a universe scan."""

    def _indexed_decisions(self) -> bool: ...


class _SelectionIndexState:
    __slots__ = ("complete_waited", "covered", "indices", "lock", "pid")

    def __init__(self) -> None:
        self.covered = 0
        self.indices: list[int] = []
        self.complete_waited = False
        self.pid = os.getpid()
        self.lock = Lock()

    def __getstate__(self) -> dict[str, Any]:
        return {
            "covered": self.covered,
            "indices": tuple(self.indices),
            "complete_waited": self.complete_waited,
        }

    def __setstate__(self, state: object) -> None:
        if not isinstance(state, dict) or set(state) != {
            "covered",
            "indices",
            "complete_waited",
        }:
            raise TypeError("Invalid selection index pickle state.")
        covered = state["covered"]
        indices = state["indices"]
        complete_waited = state["complete_waited"]
        if type(covered) is not int or covered < 0:
            raise TypeError("Selection index pickle coverage must be non-negative.")
        if not isinstance(indices, tuple) or any(
            type(index) is not int for index in indices
        ):
            raise TypeError("Selection index pickle indices must be integer tuples.")
        if type(complete_waited) is not bool:
            raise TypeError("Selection index pickle complete state must be a boolean.")
        self.covered = covered
        self.indices = list(indices)
        self.complete_waited = complete_waited
        self.pid = os.getpid()
        self.lock = Lock()

    def ensure_current_process(self) -> None:
        pid = os.getpid()
        if pid == self.pid:
            return
        self.pid = pid
        self.lock = Lock()


@dataclass(frozen=True)
class DecisionSet:
    """One immutable label (or unresolved ``None``) per universe sample."""

    universe: DatasetUniverse
    decisions: tuple[Hashable | None, ...]
    # Length/identity validation on a cold physical source can synchronously
    # prepare the complete dataset.  Keep that historical eager behavior
    # available only through an explicit opt-in; the default path fails fast
    # before touching ``DatasetUniverse.__len__``.
    allow_scan: bool = field(default=False, kw_only=True, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if not isinstance(self.decisions, tuple):
            raise TypeError("decisions must be a tuple.")
        if type(self.allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        # ``require_prepared`` traverses private wrapper storage and therefore
        # cannot trigger source preparation unless ``allow_scan`` explicitly
        # authorizes it.  This check must precede every universe length read.
        require_prepared(
            self.universe,
            "DecisionSet",
            allow_scan=self.allow_scan,
        )
        universe_length = len(self.universe)
        if len(self.decisions) != universe_length:
            raise ValueError("decisions must contain one entry per universe sample.")
        for index, decision in enumerate(self.decisions):
            if decision is not None and not isinstance(decision, Hashable):
                raise TypeError(f"decisions[{index}] must be hashable or None.")

    def _scan_allowed(self, allow_scan: bool | None = None) -> bool:
        if allow_scan is None:
            value = getattr(self, "allow_scan", False)
        else:
            value = allow_scan
        if type(value) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        return value

    def decision(
        self,
        universe_index: int,
        *,
        allow_scan: bool | None = None,
    ) -> Hashable | None:
        scan_allowed = self._scan_allowed(allow_scan)
        require_prepared(
            self.universe,
            "DecisionSet.decision",
            allow_scan=scan_allowed,
        )
        return self.decisions[_position(universe_index, len(self.universe))]

    @property
    def unknown_indices(self) -> tuple[int, ...]:
        return tuple(
            index for index, decision in enumerate(self.decisions) if decision is None
        )

    def select(
        self,
        *labels: Hashable,
        allow_scan: bool | None = None,
    ) -> StaticSelection:
        scan_allowed = self._scan_allowed(allow_scan)
        return StaticSelection(self, frozenset(labels), allow_scan=scan_allowed)

    def rebase(
        self,
        universe: DatasetUniverse,
        *,
        allow_scan: bool = False,
    ) -> DecisionSet:
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        if universe is self.universe:
            return self
        scan_allowed = allow_scan or self._scan_allowed()
        # Guard both sides before the first length/index probe.  In
        # particular, ``_sample_positions`` must not inspect
        # ``universe.dataset`` while the source is still cold.
        require_prepared(
            self.universe,
            "DecisionSet.rebase",
            allow_scan=scan_allowed,
        )
        require_prepared(
            universe,
            "DecisionSet.rebase",
            allow_scan=scan_allowed,
        )
        target_positions = _sample_positions(universe, allow_scan=scan_allowed)
        source_length = len(self.universe)
        if not scan_allowed and source_length > _MAX_LINEAGE_REBASE_SCAN:
            source_positions = _indexed_sample_positions(
                self.universe,
                allow_scan=scan_allowed,
            )
            if source_positions is None:
                raise RuntimeError(
                    "rebasing a large decision set requires a sample-id index; "
                    "pass allow_scan=True for an explicit full scan."
                )
        rebased: list[Hashable | None] = [None] * len(universe)
        seen: set[int] = set()
        source_positions = _indexed_sample_positions(
            self.universe,
            allow_scan=scan_allowed,
        )
        source_ids = (
            tuple(sorted(source_positions.items(), key=lambda item: item[1]))
            if source_positions is not None
            else tuple(
                (self.universe.sample_id(source_index), source_index)
                for source_index in range(len(self.decisions))
            )
        )
        for sample_id, source_index in source_ids:
            decision = self.decisions[source_index]
            try:
                target_index = target_positions[sample_id]
            except KeyError as exc:
                raise ValueError(
                    f"target universe is missing sample_id {sample_id!r}."
                ) from exc
            rebased[target_index] = decision
            seen.add(target_index)
        if len(seen) != len(universe):
            raise ValueError("universes do not have one-to-one sample lineage.")
        return DecisionSet(
            universe,
            tuple(rebased),
            allow_scan=scan_allowed,
        )


@dataclass(frozen=True)
class StaticSelection:
    """Select a fixed set of labels from a static decision set."""

    decision_set: DecisionSet
    labels: frozenset[Hashable]
    allow_scan: bool = field(default=False, kw_only=True, repr=False, compare=False)
    _index_state: _SelectionIndexState = field(
        default_factory=_SelectionIndexState,
        init=False,
        repr=False,
        compare=False,
    )

    def _resolved_count(self, *, allow_scan: bool, sample_count: int) -> int:
        return _cached_resolved_length(
            self, self._index_state, allow_scan=allow_scan, sample_count=sample_count
        )

    def _resolved_values(
        self, *, allow_scan: bool, sample_count: int
    ) -> tuple[int, ...]:
        return _cached_resolved_indices(
            self, self._index_state, allow_scan=allow_scan, sample_count=sample_count
        )

    def _materialized_indices(
        self, *, allow_scan: bool, sample_count: int | None, cached_only: bool = False
    ) -> tuple[int, ...] | None:
        return _cached_materialized_indices(
            self,
            self._index_state,
            allow_scan=allow_scan,
            sample_count=sample_count,
            cached_only=cached_only,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.decision_set, DecisionSet):
            raise TypeError("decision_set must be a DecisionSet.")
        if not isinstance(self.labels, frozenset):
            raise TypeError("labels must be a frozenset.")
        if type(self.allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        # Selection instances are often created directly (rather than via
        # ``DecisionSet.select``).  ``_scan_allowed`` below ORs the local and
        # decision-set permissions so that explicit preparation intent is
        # preserved without mutating this frozen dataclass.

    def _scan_allowed(self, allow_scan: bool | None = None) -> bool:
        if allow_scan is None:
            local = getattr(self, "allow_scan", False)
            if type(local) is not bool:
                raise TypeError("allow_scan must be a boolean.")
            value = local or self.decision_set._scan_allowed()
        else:
            value = allow_scan
        if type(value) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        return value

    @property
    def universe(self) -> DatasetUniverse:
        return self.decision_set.universe

    def contains(
        self,
        universe_index: int,
        *,
        allow_scan: bool | None = None,
    ) -> bool | None:
        decision = self.decision_set.decision(
            universe_index,
            allow_scan=self._scan_allowed(allow_scan),
        )
        if decision is None:
            return None
        return decision in self.labels

    def selected_index(
        self,
        position: int,
        *,
        allow_scan: bool | None = None,
    ) -> int:
        scan_allowed = self._scan_allowed(allow_scan)
        require_prepared(
            self,
            "StaticSelection.selected_index",
            allow_scan=scan_allowed,
        )
        return _cached_selected_index(
            self,
            self._index_state,
            position,
            allow_scan=scan_allowed,
        )

    @property
    def indices(self) -> tuple[int, ...]:
        require_prepared(
            self,
            "StaticSelection.indices",
            allow_scan=self._scan_allowed(),
        )
        _cached_selected_length(
            self,
            self._index_state,
            allow_scan=self._scan_allowed(),
        )
        return tuple(self._index_state.indices)

    def __len__(self) -> int:
        require_prepared(
            self,
            "StaticSelection.__len__",
            allow_scan=self._scan_allowed(),
        )
        return _cached_selected_length(
            self,
            self._index_state,
            allow_scan=self._scan_allowed(),
        )

    def rebase(
        self,
        universe: DatasetUniverse,
        *,
        allow_scan: bool = False,
    ) -> StaticSelection:
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        scan_allowed = allow_scan or self._scan_allowed()
        return StaticSelection(
            self.decision_set.rebase(universe, allow_scan=scan_allowed),
            self.labels,
            allow_scan=scan_allowed,
        )


@dataclass(frozen=True)
class _LineageSelection:
    """Lazy one-to-one selection mapping that preserves unresolved decisions."""

    source: Selection
    universe: DatasetUniverse
    source_indices: tuple[int, ...]
    _index_state: _SelectionIndexState = field(
        default_factory=_SelectionIndexState,
        init=False,
        repr=False,
        compare=False,
    )

    def _resolved_count(self, *, allow_scan: bool, sample_count: int) -> int:
        return _cached_resolved_length(
            self, self._index_state, allow_scan=allow_scan, sample_count=sample_count
        )

    def _resolved_values(
        self, *, allow_scan: bool, sample_count: int
    ) -> tuple[int, ...]:
        return _cached_resolved_indices(
            self, self._index_state, allow_scan=allow_scan, sample_count=sample_count
        )

    def _materialized_indices(
        self, *, allow_scan: bool, sample_count: int | None, cached_only: bool = False
    ) -> tuple[int, ...] | None:
        return _cached_materialized_indices(
            self,
            self._index_state,
            allow_scan=allow_scan,
            sample_count=sample_count,
            cached_only=cached_only,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.source, Selection):
            raise TypeError("source must implement the Selection protocol.")
        if not isinstance(self.universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if len(self.source_indices) != len(self.universe):
            raise ValueError("source_indices must cover the target universe.")

    def contains(self, universe_index: int) -> bool | None:
        position = _position(universe_index, len(self.universe))
        return self.source.contains(self.source_indices[position])

    def selected_index(self, position: int, *, allow_scan: bool = False) -> int:
        return _cached_selected_index(
            self,
            self._index_state,
            position,
            allow_scan=allow_scan,
        )

    def __len__(self) -> int:
        return _cached_selected_length(self, self._index_state)

    def rebase(
        self,
        universe: DatasetUniverse,
        *,
        allow_scan: bool = False,
    ) -> Selection:
        return rebase_selection(self, universe, allow_scan=allow_scan)

    @property
    def sealed(self) -> bool:
        return _sealed(self.source, "source selection")

    def wait_decision(self, universe_index: int) -> bool:
        position = _position(universe_index, len(self.universe))
        source_index = self.source_indices[position]
        wait = getattr(self.source, "wait_decision", None)
        if not callable(wait):
            state = self.source.contains(source_index)
            if state is None:
                raise UnknownDecisionError(position)
            return state
        return bool(wait(source_index))

    def wait_complete(self) -> None:
        wait = getattr(self.source, "wait_complete", None)
        if callable(wait):
            wait()

    def close(self) -> None:
        close = getattr(self.source, "close", None)
        if callable(close):
            close()


@dataclass(frozen=True)
class _PrefixProjectionSelection:
    """Apply source decisions by position over one aligned target prefix."""

    source: Selection
    universe: DatasetUniverse
    validate: bool
    _index_state: _SelectionIndexState = field(
        default_factory=_SelectionIndexState,
        init=False,
        repr=False,
        compare=False,
    )

    def _resolved_count(self, *, allow_scan: bool, sample_count: int) -> int:
        return _cached_resolved_length(
            self, self._index_state, allow_scan=allow_scan, sample_count=sample_count
        )

    def _resolved_values(
        self, *, allow_scan: bool, sample_count: int
    ) -> tuple[int, ...]:
        return _cached_resolved_indices(
            self, self._index_state, allow_scan=allow_scan, sample_count=sample_count
        )

    def _materialized_indices(
        self, *, allow_scan: bool, sample_count: int | None, cached_only: bool = False
    ) -> tuple[int, ...] | None:
        return _cached_materialized_indices(
            self,
            self._index_state,
            allow_scan=allow_scan,
            sample_count=sample_count,
            cached_only=cached_only,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.source, Selection):
            raise TypeError("source must implement the Selection protocol.")
        if not isinstance(self.universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if type(self.validate) is not bool:
            raise TypeError("validate must be a boolean.")
        if len(self.universe) > len(self.source.universe):
            raise ValueError(
                "prefix projection target cannot be longer than its source universe."
            )

    def contains(self, universe_index: int) -> bool | None:
        position = _position(universe_index, len(self.universe))
        return self.source.contains(position)

    def selected_index(self, position: int, *, allow_scan: bool = False) -> int:
        universe_index = _cached_selected_index(
            self,
            self._index_state,
            position,
            allow_scan=allow_scan,
        )
        if self.validate:
            source_id = self.source.universe.sample_id(universe_index)
            target_id = self.universe.sample_id(universe_index)
            if source_id != target_id:
                raise ValueError(
                    "prefix projection sample_id order changed at position "
                    f"{universe_index}: {source_id!r} != {target_id!r}."
                )
        return universe_index

    def __len__(self) -> int:
        return _cached_selected_length(self, self._index_state)

    def rebase(
        self,
        universe: DatasetUniverse,
        *,
        allow_scan: bool = False,
    ) -> Selection:
        return rebase_selection(self, universe, allow_scan=allow_scan)

    def wait_decision(self, universe_index: int) -> bool:
        position = _position(universe_index, len(self.universe))
        wait = getattr(self.source, "wait_decision", None)
        if not callable(wait):
            state = self.source.contains(position)
            if state is None:
                raise UnknownDecisionError(position)
            return state
        return bool(wait(position))


@dataclass(frozen=True)
class _BorrowedSelection:
    """Delegate selection behavior without claiming ownership of its source."""

    selection: Selection

    def _materialized_indices(
        self, *, allow_scan: bool, sample_count: int | None, cached_only: bool = False
    ) -> tuple[int, ...] | None:
        return _materialized_selection_indices(
            self.selection,
            allow_scan=allow_scan,
            sample_count=sample_count,
            cached_only=cached_only,
        )

    @property
    def universe(self) -> DatasetUniverse:
        return self.selection.universe

    def contains(self, universe_index: int) -> bool | None:
        return self.selection.contains(universe_index)

    def selected_index(self, position: int) -> int:
        return self.selection.selected_index(position)

    def __len__(self) -> int:
        return len(self.selection)

    def rebase(
        self,
        universe: DatasetUniverse,
        *,
        allow_scan: bool = False,
    ) -> Selection:
        return _BorrowedSelection(
            rebase_selection(self.selection, universe, allow_scan=allow_scan)
        )

    @property
    def sealed(self) -> bool:
        return _sealed(self.selection, "borrowed selection")

    def wait_decision(self, universe_index: int) -> bool:
        wait = getattr(self.selection, "wait_decision", None)
        if not callable(wait):
            state = self.selection.contains(universe_index)
            if state is None:
                raise UnknownDecisionError(universe_index)
            return state
        return bool(wait(universe_index))

    def wait_complete(self) -> None:
        wait = getattr(self.selection, "wait_complete", None)
        if callable(wait):
            wait()


class _SelectionViewState:
    __slots__ = ("closed",)

    def __init__(self) -> None:
        self.closed = False

    def claim_close(self) -> bool:
        if self.closed:
            return False
        self.closed = True
        return True


@dataclass(frozen=True)
class SelectionView(MapStyleABC):
    """A map-style view applying an ordered intersection at its boundary."""

    universe: DatasetUniverse
    selections: tuple[Selection, ...] = ()
    resources: tuple[Any, ...] = field(default=(), repr=False, compare=False)
    allow_scan: bool = field(default=False, kw_only=True, repr=False, compare=False)
    _resource_state: _SelectionViewState = field(
        default_factory=_SelectionViewState,
        init=False,
        repr=False,
        compare=False,
    )
    _index_state: _SelectionIndexState = field(
        default_factory=_SelectionIndexState,
        init=False,
        repr=False,
        compare=False,
    )

    def _resolved_count(self, *, allow_scan: bool, sample_count: int) -> int:
        return _cached_resolved_length(
            self, self._index_state, allow_scan=allow_scan, sample_count=sample_count
        )

    def _resolved_values(
        self, *, allow_scan: bool, sample_count: int
    ) -> tuple[int, ...]:
        return _cached_resolved_indices(
            self, self._index_state, allow_scan=allow_scan, sample_count=sample_count
        )

    def _materialized_indices(
        self, *, allow_scan: bool, sample_count: int | None, cached_only: bool = False
    ) -> tuple[int, ...] | None:
        self._index_state.ensure_current_process()
        with self._index_state.lock:
            if self._index_state.complete_waited:
                return tuple(self._index_state.indices)
        if cached_only:
            return None
        if not allow_scan and (
            sample_count is None or sample_count > _MAX_SELECTION_SCAN
        ):
            return None
        return self._indices_for(allow_scan=allow_scan)

    def __post_init__(self) -> None:
        if not isinstance(self.universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if not isinstance(self.selections, tuple):
            raise TypeError("selections must be a tuple.")
        if not isinstance(self.resources, tuple):
            raise TypeError("resources must be a tuple.")
        if type(self.allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        for selection in self.selections:
            if not isinstance(selection, Selection):
                raise TypeError("selections must implement the Selection protocol.")
            if selection.universe is not self.universe:
                raise ValueError("every selection must belong to the view universe.")

    def contains(self, universe_index: int) -> bool | None:
        self._require_ready()
        position = _position(universe_index, len(self.universe))
        unknown = False
        for selection in self.selections:
            selected = selection.contains(position)
            if selected is False:
                return False
            if selected is None:
                unknown = True
        return None if unknown else True

    @property
    def sealed(self) -> bool:
        """Whether neither the universe nor any selection can append decisions."""

        self._require_ready()
        return _sealed(self.universe.dataset, "selection universe") and all(
            _sealed(selection, "selection") for selection in self.selections
        )

    def wait_decision(self, universe_index: int) -> bool:
        """Wait only for unresolved decisions needed by one universe row."""

        self._require_ready()
        position = _position(universe_index, len(self.universe))
        for selection in self.selections:
            selected = selection.contains(position)
            if selected is False:
                return False
            if selected is True:
                continue
            wait = getattr(selection, "wait_decision", None)
            if not callable(wait):
                raise UnknownDecisionError(position)
            if not bool(wait(position)):
                return False
        return True

    def wait_complete(self) -> None:
        """Wait for every live selection while leaving static unknowns unchanged."""

        self._require_ready()
        for selection in self.selections:
            wait = getattr(selection, "wait_complete", None)
            if callable(wait):
                wait()

    def selected_index(
        self,
        position: int,
        *,
        allow_scan: bool | None = None,
    ) -> int:
        scan_allowed = self._scan_allowed(allow_scan)
        self._require_ready(allow_scan=scan_allowed)
        sample_count = len(self.universe)
        if not self.selections:
            return _position(position, sample_count)
        if len(self.selections) == 1:
            return _selection_scalar_index(
                self.selections[0],
                position,
                allow_scan=scan_allowed,
                sample_count=sample_count,
                state=self._index_state,
            )

        logical = operator.index(position)
        indexed = _indexed_selection_intersection(
            self.selections,
            allow_scan=scan_allowed,
            sample_count=sample_count,
        )
        if indexed is not None:
            return indexed[_position(logical, len(indexed))]
        if logical < 0:
            with self._index_state.lock:
                complete_waited = self._index_state.complete_waited
                cached_length = len(self._index_state.indices)
            if complete_waited:
                logical += cached_length
            else:
                if not scan_allowed and sample_count > _MAX_SELECTION_SCAN:
                    raise RuntimeError(
                        "SelectionView.selected_index with a negative position "
                        f"would synchronously scan {sample_count} samples; pass "
                        "allow_scan=True for an explicit full scan."
                    )
                self._fill_index(None, max_covered=sample_count)
                logical += len(self._index_state.indices)
        else:
            with self._index_state.lock:
                covered = self._index_state.covered
            scan_stop = _selection_scan_stop(
                sample_count,
                covered,
                allow_scan=scan_allowed,
            )
            self._fill_index(logical + 1, max_covered=scan_stop)
            if logical >= len(self._index_state.indices):
                if scan_stop < sample_count:
                    raise RuntimeError(
                        "SelectionView.selected_index would synchronously scan "
                        f"more than {_MAX_SELECTION_SCAN} samples; pass "
                        "allow_scan=True for an explicit full scan."
                    )
                raise IndexError("selection index out of range")
        if logical < 0 or logical >= len(self._index_state.indices):
            raise IndexError("selection index out of range")
        return self._index_state.indices[logical]

    def universe_index(
        self,
        logical_index: int,
        *,
        allow_scan: bool | None = None,
    ) -> int:
        """Map a returned logical position to the complete universe."""

        return self.selected_index(logical_index, allow_scan=allow_scan)

    @property
    def indices(self) -> tuple[int, ...]:
        return self._indices_for()

    def _indices_for(self, *, allow_scan: bool | None = None) -> tuple[int, ...]:
        """Return exact selected indexes, guarding an implicit full scan."""

        scan_allowed = self._scan_allowed(allow_scan)
        self._require_ready(allow_scan=scan_allowed)
        if not self.selections:
            sample_count = len(self.universe)
            self._require_scan(
                "SelectionView.indices",
                sample_count=sample_count,
                allow_scan=scan_allowed,
            )
            return tuple(range(sample_count))
        if len(self.selections) == 1:
            selection = self.selections[0]
            sample_count = len(self.universe)
            indexed = _materialized_selection_indices(
                selection,
                allow_scan=scan_allowed,
                sample_count=sample_count,
            )
            if indexed is not None:
                return indexed
            if not scan_allowed and sample_count <= _MAX_SELECTION_SCAN:
                # Preserve the established Selection contract for bounded
                # universes.  Some fixed mapped selections intentionally
                # report a finite cardinality even when target IDs are absent;
                # asking ``wait_complete`` for those would wait forever.
                count = len(selection)
                return tuple(
                    selection.selected_index(position) for position in range(count)
                )
            self._require_scan(
                "SelectionView.indices",
                sample_count=sample_count,
                allow_scan=scan_allowed,
            )
            # Once a complete scan is explicitly authorized, collect the
            # membership in one universe pass.  Calling ``selected_index`` for
            # every logical position can otherwise turn a linear scan into a
            # quadratic one for forward-only selections.
            return _selected_indices(selection)
        indexed_intersection = _indexed_selection_intersection(
            self.selections,
            allow_scan=scan_allowed,
            sample_count=len(self.universe),
        )
        if indexed_intersection is not None:
            return indexed_intersection
        self._require_scan(
            "SelectionView.indices",
            sample_count=len(self.universe),
            allow_scan=scan_allowed,
        )
        self._wait_complete_index()
        self._fill_index(None)
        return tuple(self._index_state.indices)

    @property
    def resolved_indices(self) -> tuple[int, ...]:
        """Return currently resolved indexes without waiting for live inputs."""

        scan_allowed = self._scan_allowed()
        self._require_ready(allow_scan=scan_allowed)
        if not self.selections:
            sample_count = len(self.universe)
            self._require_scan(
                "SelectionView.resolved_indices",
                sample_count=sample_count,
                allow_scan=scan_allowed,
            )
            return tuple(range(sample_count))
        if len(self.selections) == 1:
            selection = self.selections[0]
            return _resolved_selection_indices(
                selection,
                allow_scan=scan_allowed,
                sample_count=len(self.universe),
            )
        resolved_intersection = _resolved_indexed_selection_intersection(
            self.selections,
            allow_scan=scan_allowed,
            sample_count=len(self.universe),
        )
        if resolved_intersection is not None:
            return resolved_intersection
        self._require_scan(
            "SelectionView.resolved_indices",
            sample_count=len(self.universe),
            allow_scan=scan_allowed,
        )
        self._fill_index(None, blocking=False)
        return tuple(self._index_state.indices)

    def __len__(self) -> int:
        self._require_ready()
        if not self.selections:
            return len(self.universe)
        if len(self.selections) == 1:
            selection = self.selections[0]
            sample_count = len(self.universe)
            scan_allowed = self._scan_allowed()
            if isinstance(selection, IncrementalSelection):
                return _resolved_selection_length(
                    selection,
                    allow_scan=scan_allowed,
                    sample_count=sample_count,
                )
            indexed = _materialized_selection_indices(
                selection,
                allow_scan=scan_allowed,
                sample_count=sample_count,
            )
            if indexed is not None:
                return len(indexed)
            self._require_scan(
                "SelectionView.__len__",
                sample_count=sample_count,
                allow_scan=scan_allowed,
            )
            if scan_allowed:
                # A borrowed/rebased selection may hide its private index
                # state behind ``__len__``.  Collect membership once here so
                # the owning view's explicit scan permission is not lost at
                # that wrapper boundary (and avoid repeated scalar scans).
                return len(_selected_indices(selection))
            return len(selection)
        indexed_intersection = _indexed_selection_intersection(
            self.selections,
            allow_scan=self._scan_allowed(),
            sample_count=len(self.universe),
        )
        if indexed_intersection is not None:
            return len(indexed_intersection)
        if all(
            isinstance(selection, IncrementalSelection) for selection in self.selections
        ):
            resolved_intersection = _resolved_indexed_selection_intersection(
                self.selections,
                allow_scan=self._scan_allowed(),
                sample_count=len(self.universe),
            )
            if resolved_intersection is not None:
                return len(resolved_intersection)
            self._require_scan(
                "SelectionView.__len__",
                sample_count=len(self.universe),
            )
            self._fill_index(None, blocking=False)
            return len(self._index_state.indices)
        self._require_scan(
            "SelectionView.__len__",
            sample_count=len(self.universe),
        )
        self._wait_complete_index()
        self._fill_index(None)
        return len(self._index_state.indices)

    def resolved_length(self) -> int:
        """Return cardinality available without waiting for unresolved decisions."""

        self._require_ready()
        if not self.selections:
            return len(self.universe)
        if len(self.selections) == 1:
            return _resolved_selection_length(
                self.selections[0],
                allow_scan=self._scan_allowed(),
                sample_count=len(self.universe),
            )
        resolved_intersection = _resolved_indexed_selection_intersection(
            self.selections,
            allow_scan=self._scan_allowed(),
            sample_count=len(self.universe),
        )
        if resolved_intersection is not None:
            return len(resolved_intersection)
        self._require_scan(
            "SelectionView.resolved_length",
            sample_count=len(self.universe),
        )
        self._fill_index(None, blocking=False)
        return len(self._index_state.indices)

    def __getitem__(self, index: int) -> Sample:
        return self.universe[self.universe_index(index)]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        universe_indexes = tuple(self.universe_index(index) for index in indexes)
        return self.universe.__getitems__(universe_indexes)

    def sample_id(self, index: int) -> str:
        return self.universe.sample_id(self.universe_index(index))

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        universe_indexes = tuple(self.universe_index(index) for index in indexes)
        return self.universe.sample_ids(universe_indexes)

    def universe_id(self) -> str | None:
        self._require_ready()
        return self.universe.universe_id()

    def global_index(self, index: int) -> int:
        return self.universe.global_index(self.universe_index(index))

    def cost_row(self, index: int) -> Any:
        return self.universe.cost_row(self.universe_index(index))

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
        allow_scan: bool | None = None,
    ) -> Iterator[Sequence[int]]:
        self._require_ready(allow_scan=allow_scan)
        prefix = active_shuffle_prefix()
        if not self.selections:
            yield from self.universe._shuffle(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        indices = self._indices_for(allow_scan=allow_scan)
        source_prefix: int | None = None
        if prefix is not None:
            # ``indices`` is already exact, so avoid a second cardinality
            # query which could take a separate full-scan path.
            logical_count = planned_shuffle_length(len(indices))
            indices = indices[:logical_count]
            source_prefix = 0 if not indices else max(indices) + 1
        context = nullcontext() if prefix is None else shuffle_prefix(source_prefix)
        with context:
            yield from selected_index_groups(
                self.universe,
                indices,
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
                indices_sorted=True,
            )

    def select(
        self,
        selection: Selection,
        *,
        allow_scan: bool | None = None,
    ) -> SelectionView:
        if not isinstance(selection, Selection):
            raise TypeError("selection must implement the Selection protocol.")
        if selection.universe is not self.universe:
            raise ValueError("selection must belong to the view universe.")
        scan_allowed = self._scan_allowed(allow_scan)
        return SelectionView(
            self.universe,
            self.selections + (selection,),
            self.resources,
            allow_scan=scan_allowed,
        )

    def _require_ready(self, *, allow_scan: bool | None = None) -> None:
        """Ensure read operations do not implicitly prepare a physical source."""

        require_prepared(
            self,
            "SelectionView",
            allow_scan=self._scan_allowed(allow_scan),
        )

    def _scan_allowed(self, allow_scan: bool | None = None) -> bool:
        if allow_scan is None:
            value = getattr(self, "allow_scan", False)
            if type(value) is not bool:
                raise TypeError("allow_scan must be a boolean.")
            return value
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        return allow_scan

    def _require_scan(
        self,
        operation: str,
        *,
        sample_count: int,
        allow_scan: bool | None = None,
    ) -> None:
        if self._scan_allowed(allow_scan):
            return
        if sample_count <= _MAX_SELECTION_SCAN:
            return
        raise RuntimeError(
            f"{operation} would synchronously scan {sample_count} samples; "
            "pass allow_scan=True for an explicit full scan."
        )

    def _fill_index(
        self,
        selected_count: int | None,
        *,
        blocking: bool = True,
        max_covered: int | None = None,
    ) -> None:
        state = self._index_state
        with state.lock:
            sample_count = len(self.universe)
            coverage_limit = (
                sample_count
                if max_covered is None
                else min(
                    sample_count,
                    max_covered,
                )
            )
            while state.covered < coverage_limit and (
                selected_count is None or len(state.indices) < selected_count
            ):
                position = state.covered
                if blocking:
                    selected = _blocking_contains(self, position)
                else:
                    selected = self.contains(position)
                    if selected is None:
                        break
                if selected:
                    state.indices.append(position)
                state.covered += 1

    def _wait_complete_index(self) -> None:
        state = self._index_state
        with state.lock:
            if state.complete_waited:
                return
            # A fixed ID-mapped selection can have target rows that are
            # permanently absent from the published source.  Such a selection
            # intentionally remains ``sealed=False`` so it can distinguish
            # unresolved future rows from absent IDs, but waiting for its
            # global completion would never return.  Let the bounded index
            # fill resolve each row through ``wait_decision`` instead.  Inputs
            # without a per-row waiter retain the historical bulk wait path.
            for selection in self.selections:
                wait_decision = getattr(selection, "wait_decision", None)
                sealed = getattr(selection, "sealed", None)
                if sealed is False and callable(wait_decision):
                    continue
                wait_complete = getattr(selection, "wait_complete", None)
                if callable(wait_complete):
                    wait_complete()
            state.complete_waited = True

    def rebase(
        self,
        universe: DatasetUniverse,
        *,
        allow_scan: bool = False,
    ) -> SelectionView:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        scan_allowed = allow_scan or self._scan_allowed()
        self._require_ready(allow_scan=scan_allowed)
        require_prepared(universe, "SelectionView.rebase", allow_scan=scan_allowed)
        return SelectionView(
            universe,
            tuple(
                _BorrowedSelection(
                    rebase_selection(selection, universe, allow_scan=scan_allowed)
                )
                for selection in self.selections
            ),
            (self,),
            allow_scan=scan_allowed,
        )

    def project(
        self,
        universe: DatasetUniverse,
        *,
        allow_scan: bool = False,
    ) -> SelectionView:
        """Project this selection onto a lineage-preserving target subset."""

        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        scan_allowed = allow_scan or self._scan_allowed()
        self._require_ready(allow_scan=scan_allowed)
        require_prepared(universe, "SelectionView.project", allow_scan=scan_allowed)
        return SelectionView(
            universe,
            tuple(
                _BorrowedSelection(
                    project_selection(selection, universe, allow_scan=scan_allowed)
                )
                for selection in self.selections
            ),
            (self,),
            allow_scan=scan_allowed,
        )

    def project_prefix(
        self,
        universe: DatasetUniverse,
        *,
        validate: bool = True,
    ) -> SelectionView:
        """Project onto an aligned target prefix, validating rows when read."""

        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        if type(validate) is not bool:
            raise TypeError("validate must be a boolean.")
        self._require_ready()
        require_prepared(
            universe, "SelectionView.project_prefix", allow_scan=self._scan_allowed()
        )
        return SelectionView(
            universe,
            tuple(
                _BorrowedSelection(
                    _PrefixProjectionSelection(selection, universe, validate)
                )
                for selection in self.selections
            ),
            (self,),
            allow_scan=self._scan_allowed(),
        )

    def close(self) -> None:
        if not self._resource_state.claim_close():
            return
        error: BaseException | None = None
        try:
            self.universe.close()
        except BaseException as exc:
            error = exc
        for selection in reversed(self.selections):
            close = getattr(selection, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except BaseException as exc:
                if error is None:
                    error = exc
        for resource in reversed(self.resources):
            close = getattr(resource, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def __enter__(self) -> SelectionView:
        self.universe.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


class _LiveSelectionView(LiveMapStyleABC):
    """Non-blocking append-only intersection over a growing universe.

    Only the longest universe prefix resolved by every selection contributes
    returned indexes. Later refreshes can therefore append selected indexes but
    can never insert before or mutate an already visible position.
    """

    def __init__(
        self,
        universe: DatasetUniverse,
        selections: Sequence[Selection],
        *,
        resources: Sequence[Any],
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> None:
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        resolved = tuple(selections)
        for selection in resolved:
            if not isinstance(selection, Selection):
                raise TypeError("selections must implement the Selection protocol.")
            if selection.universe is not universe:
                raise ValueError("every selection must belong to the view universe.")
        timeout = optional_non_negative_float("timeout", timeout)
        poll_interval = positive_float("poll_interval", poll_interval)
        self._universe = universe
        self._selections = resolved
        self._resources = tuple(resources)
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._covered: int = 0
        self._indices: list[int] = []
        self._sealed = False
        self._closed = False
        self._pid = os.getpid()
        self._lock = Lock()
        # Opening a live reader should publish only a bounded prefix.  Avoid
        # probing an unprepared AnyDataset here because ``len`` would prepare
        # its complete physical source before the caller can choose a worker.
        if not (
            isinstance(self._universe.dataset, AnyDataset)
            and self._universe.dataset._dataset is None
        ):
            self._refresh(limit=1024)

    def __getstate__(self) -> dict[str, Any]:
        self._reset_after_fork()
        return {
            "universe": self._universe,
            "selections": self._selections,
            "resources": self._resources,
            "timeout": self._timeout,
            "poll_interval": self._poll_interval,
            "covered": self._covered,
            "indices": tuple(self._indices),
            "sealed": self._sealed,
            "closed": self._closed,
        }

    def __setstate__(self, state: object) -> None:
        expected = {
            "universe",
            "selections",
            "resources",
            "timeout",
            "poll_interval",
            "covered",
            "indices",
            "sealed",
            "closed",
        }
        if not isinstance(state, Mapping) or set(state) != expected:
            raise TypeError("Invalid live selection view pickle state.")
        universe = state["universe"]
        selections = state["selections"]
        resources = state["resources"]
        indices = state["indices"]
        covered = state["covered"]
        sealed = state["sealed"]
        closed = state["closed"]
        if not isinstance(universe, DatasetUniverse):
            raise TypeError(
                "Live selection view pickle universe must be a DatasetUniverse."
            )
        if not isinstance(selections, tuple) or not isinstance(resources, tuple):
            raise TypeError(
                "Live selection view pickle selections and resources must be tuples."
            )
        if not isinstance(indices, tuple) or any(
            type(index) is not int for index in indices
        ):
            raise TypeError(
                "Live selection view pickle indices must be an integer tuple."
            )
        if type(covered) is not int or covered < 0:
            raise TypeError("Live selection view pickle coverage must be non-negative.")
        if type(sealed) is not bool or type(closed) is not bool:
            raise TypeError(
                "Live selection view pickle lifecycle states must be boolean."
            )
        self._universe = universe
        self._selections = selections
        self._resources = resources
        self._timeout = optional_non_negative_float(
            "timeout",
            state["timeout"],
        )
        self._poll_interval = positive_float(
            "poll_interval",
            state["poll_interval"],
        )
        self._covered = covered
        self._indices = list(indices)
        self._sealed = sealed
        self._closed = closed
        self._pid = os.getpid()
        self._lock = Lock()

    @classmethod
    def projected(
        cls,
        source: object,
        universe: DatasetUniverse,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.1,
    ) -> _LiveSelectionView:
        """Project one live selection onto an aligned one-to-one target."""

        timeout = optional_non_negative_float("timeout", timeout)
        poll_interval = positive_float("poll_interval", poll_interval)
        selected = live_selection(source)
        if selected is None:
            if not isinstance(source, Selection):
                raise TypeError("source must carry a fixed or live selection.")
            selected = source
        elif not isinstance(selected, _LiveSelectionView):
            raise TypeError("live selection reader returned an invalid view.")
        projected = _AppendOnlyProjectedSelection(
            selected,
            universe,
            poll_interval=poll_interval,
        )
        return cls(
            universe,
            (projected,),
            resources=(universe, source),
            timeout=timeout,
            poll_interval=poll_interval,
        )

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    @property
    def selections(self) -> tuple[Selection, ...]:
        return self._selections

    def _refresh(self, *, limit: int | None = None) -> None:
        self._reset_after_fork()
        if self._sealed or self._closed:
            return
        with self._lock:
            if self._sealed or self._closed:
                return
            sample_count = len(self.universe)
            refresh_stop = (
                sample_count
                if limit is None
                else min(sample_count, max(self._covered + 1024, limit))
            )
            direct = self._direct_selection()
            if not self.selections:
                self._covered = sample_count
            elif direct is not None:
                full_refresh = getattr(direct, "_resolved_length_full", None)
                if limit is None and callable(full_refresh):
                    self._covered = _validated_resolved_length(
                        full_refresh(),
                        self.universe,
                    )
                else:
                    self._covered = min(direct.resolved_length(), refresh_stop)
            else:
                while self._covered < refresh_stop:
                    position = self._covered
                    states = tuple(
                        selection.contains(position) for selection in self.selections
                    )
                    if any(state is None for state in states):
                        break
                    if all(states):
                        self._indices.append(position)
                    self._covered += 1
            coverage_complete = direct is not None or self._covered == sample_count
            self._sealed = (
                _sealed(self.universe.dataset, "live selection universe")
                and all(
                    _sealed(selection, "live selection")
                    for selection in self.selections
                )
                and coverage_complete
            )

    def _refresh_impl(self) -> None:
        self._refresh()

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        prefix = active_shuffle_prefix()
        if not self.selections:
            yield from self.universe._shuffle(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        source_prefix: int | None = None
        if prefix is not None:
            current = len(self)
            if current < prefix:
                self.wait_until(prefix)
                current = len(self)
            logical_count = planned_shuffle_length(current)
            indices = self.indices[:logical_count]
            source_prefix = 0 if not indices else max(indices) + 1
        else:
            indices = self.indices
        context = nullcontext() if prefix is None else shuffle_prefix(source_prefix)
        with context:
            yield from selected_index_groups(
                self.universe,
                indices,
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
                indices_sorted=True,
            )

    def contains(self, universe_index: int) -> bool | None:
        self._ensure_open()
        position = _position(universe_index, len(self.universe))
        self._refresh(limit=position + 1)
        if not self.selections:
            return True
        direct = self._direct_selection()
        if direct is not None:
            return direct.contains(position)
        if position >= self._covered:
            return None
        offset = bisect_left(self._indices, position)
        return offset < len(self._indices) and self._indices[offset] == position

    def _wait_for(self, count: int) -> None:
        self._ensure_open()
        self._refresh(limit=count)
        if self._visible_count() >= count:
            return
        warnings.warn(
            "Live mapped position is not committed yet; waiting for the "
            f"universe and all selections to reach returned sample {count}.",
            RuntimeWarning,
            stacklevel=3,
        )
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while True:
            time.sleep(self._poll_interval)
            self._refresh(limit=count)
            if self._visible_count() >= count or self._sealed:
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Live selection did not resolve {count} returned samples "
                    "within timeout."
                )

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        """Wait until at least ``count`` samples pass every selection."""

        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError("count must be an integer.")
        if count < 0:
            raise ValueError("count must be non-negative.")
        timeout = optional_non_negative_float("timeout", timeout)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            self._ensure_open()
            self._refresh(limit=count)
            if self.__len__() >= count:
                return
            if self._sealed:
                raise IndexError(
                    f"Live selection is sealed at {self.__len__()} returned "
                    f"samples; cannot reach {count}."
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Live selection did not resolve {count} returned samples "
                    "within timeout."
                )
            time.sleep(self._poll_interval)

    def wait_decision(self, universe_index: int) -> bool:
        """Wait until every selection resolves one universe position."""

        position = _position(universe_index, len(self.universe))
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while True:
            state = self.contains(position)
            if state is not None:
                return state
            if self._sealed:
                raise UnknownDecisionError(position)
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Live selection did not resolve universe index {position} "
                    "within timeout."
                )
            time.sleep(self._poll_interval)

    def wait_complete(self) -> None:
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        while not self.sealed:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Live selection did not seal within timeout.")
            time.sleep(self._poll_interval)

    def selected_index(
        self,
        position: int,
        *,
        allow_scan: bool = False,
    ) -> int:
        """Resolve one live ordinal without an implicit unbounded wait.

        A live view over opaque selections can only discover its next selected
        ordinal by probing the unresolved universe prefix.  Keep that
        foreground probe bounded for large universes; callers that own the
        eventual wait/scan can opt in explicitly with ``allow_scan=True``.
        Direct incremental selections retain their existing append-only
        waiting contract because they expose a resolved-length index.
        """

        self._ensure_open()
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        logical = operator.index(position)
        direct = self._direct_selection()

        # An unfiltered live universe has no membership work to perform.  Keep
        # its historical refresh/negative-index behavior unchanged.
        if not self.selections:
            if logical < 0:
                self._refresh(limit=self._visible_count())
                logical += self._visible_count()
            if logical < 0:
                raise IndexError("live selection index out of range")
            if logical >= self._visible_count():
                self._refresh(limit=logical + 1)
            if logical >= self._visible_count():
                self._wait_for(logical + 1)
            if logical >= self._visible_count():
                raise IndexError("live selection index out of range")
            return logical

        # A single IncrementalSelection already owns an append-only resolved
        # index.  Preserve its exact delegation (including custom counters),
        # while forwarding the explicit scan permission to the projected
        # implementation that can otherwise perform a full lineage refresh.
        if direct is not None:
            if logical < 0:
                self._refresh(limit=self._visible_count())
                logical += self._visible_count()
            if logical < 0:
                raise IndexError("live selection index out of range")
            if logical >= self._visible_count():
                self._refresh(limit=logical + 1)
            if logical >= self._visible_count():
                self._wait_for(logical + 1)
            if logical >= self._visible_count():
                raise IndexError("live selection index out of range")
            if isinstance(direct, _AppendOnlyProjectedSelection):
                return direct.selected_index(logical, allow_scan=allow_scan)
            return direct.selected_index(logical)

        # Opaque intersections are different: ``_wait_for`` can block until a
        # stream seals, and each ``contains`` probe may be a substantial CPU or
        # I/O operation.  Reuse any visible prefix first, then extend coverage
        # by at most one bounded budget on a large default path.
        with self._lock:
            covered = self._covered
            visible = len(self._indices)
            sealed = self._sealed

        # A cache hit should remain allocation/length-refresh free.  In
        # particular, ``DatasetUniverse.__len__`` may refresh a growing
        # physical source, so defer that probe until a guard decision is
        # actually needed.
        if logical >= 0 and logical < visible:
            return self._indices[logical]

        sample_count = len(self.universe)

        if logical < 0:
            # The exact cardinality is available only after the current
            # universe prefix is complete.  Do not infer it from a partial
            # append-only prefix, since that would make ``-1`` unstable.
            if not allow_scan and sample_count > _MAX_SELECTION_SCAN:
                if not sealed and covered < sample_count:
                    raise RuntimeError(
                        "Live selection.selected_index with a negative position "
                        f"would synchronously scan {sample_count} samples; pass "
                        "allow_scan=True for an explicit full scan."
                    )
            if allow_scan or sample_count <= _MAX_SELECTION_SCAN:
                self._refresh(limit=self._visible_count())
                with self._lock:
                    visible = len(self._indices)
                    covered = self._covered
                    sealed = self._sealed
            if not sealed and covered < sample_count:
                # This can only occur for an inconsistent third-party sealed
                # signal, but failing fast is preferable to returning a
                # guessed negative position.
                raise RuntimeError(
                    "Live selection.selected_index could not resolve its "
                    "negative position without waiting; pass allow_scan=True "
                    "for an explicit full scan."
                )
            logical += visible
            if logical < 0:
                raise IndexError("live selection index out of range")
            if logical >= visible:
                raise IndexError("live selection index out of range")
            return self._indices[logical]

        if allow_scan or sample_count <= _MAX_SELECTION_SCAN:
            # Preserve the historical exact/live wait behavior for explicitly
            # authorized or bounded universes.
            self._refresh(limit=logical + 1)
            if logical >= self._visible_count():
                self._wait_for(logical + 1)
            if logical >= self._visible_count():
                raise IndexError("live selection index out of range")
            return self._indices[logical]

        scan_stop = _selection_scan_stop(
            sample_count,
            covered,
            allow_scan=False,
        )
        # ``_refresh`` may itself grow by its normal 1024-row chunk.  Passing
        # this capped limit keeps that implementation detail within the
        # per-call scan budget.
        self._refresh(limit=min(sample_count, scan_stop, logical + 1))
        with self._lock:
            visible = len(self._indices)
            covered = self._covered
            sealed = self._sealed
        if logical < visible:
            return self._indices[logical]
        if scan_stop < sample_count:
            raise RuntimeError(
                "Live selection.selected_index would synchronously scan more "
                f"than {_MAX_SELECTION_SCAN} samples; pass allow_scan=True "
                "for an explicit full scan."
            )
        if covered < sample_count and sealed:
            raise UnknownDecisionError(covered)
        if covered >= sample_count or sealed:
            raise IndexError("live selection index out of range")
        # The current universe is fully covered but remains appendable.  Do
        # not wait for future rows on a default scalar lookup.
        raise RuntimeError(
            "Live selection.selected_index would wait for additional samples; "
            "pass allow_scan=True for an explicit wait."
        )

    def universe_index(
        self,
        logical_index: int,
        *,
        allow_scan: bool = False,
    ) -> int:
        return self.selected_index(logical_index, allow_scan=allow_scan)

    @property
    def indices(self) -> tuple[int, ...]:
        self._ensure_open()
        self._refresh()
        if not self.selections:
            return tuple(range(len(self.universe)))
        direct = self._direct_selection()
        if direct is not None:
            return tuple(
                direct.selected_index(position)
                for position in range(self._visible_count())
            )
        return tuple(self._indices)

    @property
    def resolved_indices(self) -> tuple[int, ...]:
        """Return the current append-only index prefix without waiting."""

        self._ensure_open()
        self._refresh(limit=1024)
        if not self.selections:
            return tuple(range(self._visible_count()))
        direct = self._direct_selection()
        if direct is not None:
            indexes = getattr(direct, "resolved_indices", None)
            if indexes is not None:
                if callable(indexes):
                    indexes = indexes()
                return tuple(cast(Iterable[int], indexes))
            return tuple(
                direct.selected_index(position)
                for position in range(self._visible_count())
            )
        return tuple(self._indices)

    def __len__(self) -> int:
        self._ensure_open()
        self._refresh(limit=1024)
        return self._visible_count()

    def __getitem__(self, index: int) -> Sample:
        return self.universe[self.universe_index(index)]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        universe_indexes = self._universe_indexes(indexes)
        return self.universe.__getitems__(universe_indexes)

    def _universe_indexes(self, indexes: Sequence[int]) -> tuple[int, ...]:
        raw = tuple(operator.index(index) for index in indexes)
        if not raw:
            return ()
        self._ensure_open()
        visible = self._visible_count()
        if any(index < 0 or index >= visible for index in raw):
            positive = tuple(index for index in raw if index >= 0)
            self._refresh(limit=(max(positive, default=0) + 1))
            visible = self._visible_count()
        pending = tuple(index for index in raw if index >= visible)
        if pending:
            self._wait_for(max(pending) + 1)
            visible = self._visible_count()
        result: list[int] = []
        for index in raw:
            logical = index + visible if index < 0 else index
            if logical < 0 or logical >= visible:
                raise IndexError("live selection index out of range")
            if not self.selections:
                result.append(logical)
            elif (direct := self._direct_selection()) is not None:
                result.append(direct.selected_index(logical))
            else:
                result.append(self._indices[logical])
        return tuple(result)

    def _visible_count(self) -> int:
        if not self.selections or self._direct_selection() is not None:
            return self._covered
        return len(self._indices)

    def resolved_length(self) -> int:
        """Return the current append-only selected prefix without waiting."""

        self._ensure_open()
        self._refresh(limit=1024)
        return self._visible_count()

    def _direct_selection(self) -> IncrementalSelection | None:
        if len(self.selections) != 1:
            return None
        selection = self.selections[0]
        if isinstance(selection, IncrementalSelection):
            return selection
        return None

    def sample_id(self, index: int) -> str:
        return self.universe.sample_id(self.universe_index(index))

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        return self.universe.sample_ids(self._universe_indexes(indexes))

    def universe_id(self) -> str | None:
        return self.universe.universe_id()

    def global_index(self, index: int) -> int:
        return self.universe.global_index(self.universe_index(index))

    def cost_row(self, index: int) -> Any:
        return self.universe.cost_row(self.universe_index(index))

    @property
    def sealed(self) -> bool:
        self._ensure_open()
        self._refresh()
        return self._sealed

    def rebase(self, universe: DatasetUniverse) -> Selection:
        if universe is self.universe:
            return self
        return _AppendOnlyProjectedSelection(
            self,
            universe,
            poll_interval=self._poll_interval,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        error: BaseException | None = None
        closed: set[int] = set()
        for resource in reversed(self._resources):
            if id(resource) in closed:
                continue
            closed.add(id(resource))
            close = getattr(resource, "close", None)
            if not callable(close):
                continue
            try:
                close()
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def __enter__(self) -> _LiveSelectionView:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _ensure_open(self) -> None:
        self._reset_after_fork()
        if self._closed:
            raise RuntimeError("live selection view is closed.")

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        self._pid = pid
        self._lock = Lock()


def live_selection(value: object) -> object | None:
    """Return the internal composable live selection carried by a reader."""

    if isinstance(value, _LiveSelectionView):
        return value
    accessor = getattr(value, "_live_selection_view", None)
    if not callable(accessor):
        return None
    resolved = accessor()
    if not isinstance(resolved, _LiveSelectionView):
        raise TypeError("live selection accessor returned an invalid view.")
    return resolved


class _AppendOnlyProjectedSelection:
    """Incrementally validate and project one aligned append-only lineage."""

    def __init__(
        self,
        source: Selection,
        universe: DatasetUniverse,
        *,
        poll_interval: float,
    ) -> None:
        if not isinstance(source, Selection):
            raise TypeError("source must implement the Selection protocol.")
        if not isinstance(universe, DatasetUniverse):
            raise TypeError("universe must be a DatasetUniverse.")
        poll_interval = positive_float("poll_interval", poll_interval)
        self.source = source
        self._universe = universe
        self._poll_interval = poll_interval
        self._validated = 0
        self._resolved = 0
        self._indices: list[int] = []
        self._pid = os.getpid()
        self._lock = Lock()

    def __getstate__(self) -> dict[str, Any]:
        self._reset_after_fork()
        return {
            "source": self.source,
            "universe": self._universe,
            "poll_interval": self._poll_interval,
            "validated": self._validated,
            "resolved": self._resolved,
            "indices": tuple(self._indices),
        }

    def __setstate__(self, state: object) -> None:
        expected = {
            "source",
            "universe",
            "poll_interval",
            "validated",
            "resolved",
            "indices",
        }
        if not isinstance(state, Mapping) or set(state) != expected:
            raise TypeError("Invalid projected selection pickle state.")
        source = state["source"]
        universe = state["universe"]
        validated = state["validated"]
        resolved = state["resolved"]
        indices = state["indices"]
        if not isinstance(source, Selection):
            raise TypeError("Projected selection pickle source must be a Selection.")
        if not isinstance(universe, DatasetUniverse):
            raise TypeError(
                "Projected selection pickle universe must be a DatasetUniverse."
            )
        if type(validated) is not int or type(resolved) is not int:
            raise TypeError("Projected selection pickle positions must be integers.")
        if not isinstance(indices, tuple) or any(
            type(index) is not int for index in indices
        ):
            raise TypeError(
                "Projected selection pickle indices must be an integer tuple."
            )
        self.source = source
        self._universe = universe
        self._poll_interval = positive_float(
            "poll_interval",
            state["poll_interval"],
        )
        self._validated = validated
        self._resolved = resolved
        self._indices = list(indices)
        self._pid = os.getpid()
        self._lock = Lock()

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    def _refresh(self, *, limit: int | None = None) -> None:
        self._reset_after_fork()
        with self._lock:
            source_count = len(self.source.universe)
            target_count = len(self.universe)
            available = min(source_count, target_count)
            validation_stop = available if limit is None else min(available, limit)
            while self._validated < validation_stop:
                position = self._validated
                source_id = self.source.universe.sample_id(position)
                target_id = self.universe.sample_id(position)
                if source_id != target_id:
                    raise ValueError(
                        "append-only projection sample_id order changed at "
                        f"position {position}: {source_id!r} != {target_id!r}."
                    )
                self._validated += 1
            while self._resolved < self._validated:
                position = self._resolved
                selected = self.source.contains(position)
                if selected is None:
                    break
                if selected:
                    self._indices.append(position)
                self._resolved += 1
            if limit is not None:
                return
            source_sealed = _sealed(
                self.source.universe.dataset,
                "projection source universe",
            )
            target_sealed = _sealed(
                self.universe.dataset,
                "projection target universe",
            )
            if source_sealed and target_count > source_count:
                raise ValueError(
                    "append-only projection target contains sample_ids beyond the "
                    "sealed source universe."
                )
            if source_sealed and target_sealed and source_count != target_count:
                raise ValueError(
                    "append-only projected universes must have one-to-one sample "
                    "lineage when sealed."
                )

    def contains(self, universe_index: int) -> bool | None:
        position = operator.index(universe_index)
        if 0 <= position < self._validated:
            return self.source.contains(position)
        position = _position(position, len(self.universe))
        self._refresh(limit=position + 1)
        if position >= self._validated:
            return None
        return self.source.contains(position)

    @property
    def sealed(self) -> bool:
        self._refresh()
        return (
            _sealed(self.source, "projection source selection")
            and _sealed(self.universe.dataset, "projection target universe")
            and self._validated == len(self.universe)
        )

    def wait_decision(self, universe_index: int) -> bool:
        position = _position(universe_index, len(self.universe))
        while True:
            state = self.contains(position)
            if state is not None:
                return state
            if self.sealed:
                raise UnknownDecisionError(position)
            time.sleep(self._poll_interval)

    def wait_complete(self) -> None:
        while not self.sealed:
            time.sleep(self._poll_interval)
        if self._resolved < len(self.universe):
            raise UnknownDecisionError(self._resolved)

    def selected_index(
        self,
        position: int,
        *,
        allow_scan: bool = False,
    ) -> int:
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        logical = operator.index(position)
        sample_count = len(self.universe)

        # Small universes and explicit opt-in retain the historical exact/live
        # behavior, including waiting for an append-only source to resolve.
        if allow_scan or sample_count <= _MAX_SELECTION_SCAN:
            if logical < 0:
                logical += len(self)
            if logical < 0:
                raise IndexError("selection index out of range")
            while True:
                if logical < len(self._indices):
                    return self._indices[logical]
                self._refresh(
                    limit=min(
                        sample_count,
                        max(self._validated + 1024, self._resolved + 1),
                    )
                )
                if logical < len(self._indices):
                    return self._indices[logical]
                if self.sealed:
                    if logical < len(self._indices):
                        return self._indices[logical]
                    if self._resolved < sample_count:
                        raise UnknownDecisionError(self._resolved)
                    raise IndexError("selection index out of range")
                time.sleep(self._poll_interval)

        # A negative ordinal needs the exact cardinality.  It is safe only when
        # the append-only projection has already resolved its complete target.
        if logical < 0:
            if self._validated >= sample_count and self._resolved >= sample_count:
                logical += len(self._indices)
            else:
                raise RuntimeError(
                    "Append-only projected selected_index with a negative "
                    f"position would synchronously scan more than {_MAX_SELECTION_SCAN} "
                    "samples; pass allow_scan=True for an explicit full scan."
                )
        if logical < 0:
            raise IndexError("selection index out of range")
        if logical < len(self._indices):
            return self._indices[logical]

        # Extend only one bounded prefix per foreground lookup.  Do not call
        # ``sealed`` here: that property intentionally performs a complete
        # refresh and would defeat this guard.
        scan_stop = min(
            sample_count,
            max(self._validated, self._resolved) + _MAX_SELECTION_SCAN,
        )
        while logical >= len(self._indices):
            next_limit = min(
                scan_stop,
                max(self._validated + 1024, self._resolved + 1),
            )
            if next_limit <= max(self._validated, self._resolved):
                break
            self._refresh(limit=next_limit)
            if logical < len(self._indices):
                return self._indices[logical]
            if max(self._validated, self._resolved) >= scan_stop:
                break

        if logical < len(self._indices):
            return self._indices[logical]
        if scan_stop < sample_count:
            raise RuntimeError(
                "Append-only projected selected_index would synchronously scan "
                f"more than {_MAX_SELECTION_SCAN} samples; pass "
                "allow_scan=True for an explicit full scan."
            )
        if self._resolved < sample_count:
            raise UnknownDecisionError(self._resolved)
        raise IndexError("selection index out of range")

    def __len__(self) -> int:
        self.wait_complete()
        return len(self._indices)

    def resolved_length(self) -> int:
        """Return the currently resolved projected selection prefix."""

        self._refresh(
            limit=min(
                len(self.universe),
                max(self._validated + 1024, self._resolved + 1),
            )
        )
        return len(self._indices)

    def _resolved_length_full(self) -> int:
        """Refresh the complete currently visible prefix for exact readers."""

        self._refresh()
        return len(self._indices)

    @property
    def resolved_indices(self) -> tuple[int, ...]:
        """Return the currently resolved projected indexes without waiting."""

        self._refresh(
            limit=min(
                len(self.universe),
                max(self._validated + 1024, self._resolved + 1),
            )
        )
        return tuple(self._indices)

    def rebase(self, universe: DatasetUniverse) -> Selection:
        if universe is self.universe:
            return self
        return _AppendOnlyProjectedSelection(
            self,
            universe,
            poll_interval=self._poll_interval,
        )

    def _reset_after_fork(self) -> None:
        pid = os.getpid()
        if pid == self._pid:
            return
        self._pid = pid
        self._lock = Lock()


def _selection_scan_stop(
    sample_count: int,
    covered: int,
    *,
    allow_scan: bool,
) -> int:
    """Return the furthest universe row a scalar lookup may inspect."""

    if type(sample_count) is not int or sample_count < 0:
        raise ValueError("selection sample_count must be a non-negative integer.")
    if type(covered) is not int or covered < 0:
        raise ValueError("selection coverage must be a non-negative integer.")
    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if allow_scan or sample_count <= _MAX_SELECTION_SCAN:
        return sample_count
    # Coverage is append-only for all cached selection implementations.  A
    # scalar lookup may therefore extend the existing prefix by one bounded
    # budget without repeating work already paid for by an earlier lookup.
    return min(sample_count, covered + _MAX_SELECTION_SCAN)


def _decision_index_backed(selection: Selection) -> bool:
    """Whether a selection exposes the private logarithmic decision index."""

    return (
        isinstance(selection, _IndexedDecisionSelection)
        and selection._indexed_decisions()
    )


def _selection_scalar_index(
    selection: Selection,
    position: int,
    *,
    allow_scan: bool,
    sample_count: int,
    state: _SelectionIndexState | None = None,
) -> int:
    """Resolve one selected ordinal without an implicit unbounded scan.

    Selection is deliberately a small duck-typed protocol, so an arbitrary
    implementation's ``selected_index`` method cannot be assumed to be
    indexed.  Known built-ins use their own indexed/cached paths; unknown
    implementations fall back to the shared membership cache, whose default
    foreground coverage is bounded by ``_MAX_SELECTION_SCAN``.
    """

    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if type(sample_count) is not int or sample_count < 0:
        raise ValueError("selection sample_count must be a non-negative integer.")

    # Borrowed wrappers are transparent.  Unwrapping here also lets an outer
    # SelectionView's explicit ``allow_scan`` reach the built-in cached path.
    if isinstance(selection, _BorrowedSelection):
        return _selection_scalar_index(
            selection.selection,
            position,
            allow_scan=allow_scan,
            sample_count=sample_count,
            state=state,
        )

    if isinstance(selection, SelectionView):
        return selection.selected_index(position, allow_scan=allow_scan)

    if isinstance(selection, _LiveSelectionView):
        # Live views own their append-only waiting contract.  Forward the
        # caller's explicit scan permission so opaque live intersections do
        # not silently fall back to an unbounded wait.
        return selection.selected_index(position, allow_scan=allow_scan)

    if isinstance(selection, _AppendOnlyProjectedSelection):
        return selection.selected_index(position, allow_scan=allow_scan)

    if isinstance(
        selection, (StaticSelection, _LineageSelection, _PrefixProjectionSelection)
    ):
        # Call the concrete method so prefix projections retain their
        # per-access lineage validation after the cached lookup.
        return selection.selected_index(position, allow_scan=allow_scan)

    # A concrete immutable index is safe even on a very large universe.  Read
    # it through the guarded helper so a legacy property cannot be evaluated
    # on an unbounded foreground path.
    indexed = _materialized_selection_indices(
        selection,
        allow_scan=allow_scan,
        sample_count=sample_count,
    )
    if indexed is not None:
        return indexed[_position(position, len(indexed))]

    if _decision_index_backed(selection):
        # Decision selections validate any required lineage before delegating
        # to their logarithmic segment index.  No universe membership scan is
        # introduced here.
        return selection.selected_index(position)

    # Unknown implementations are resolved through contains() under the shared
    # cache instead of trusting an opaque selected_index method.  Explicit
    # opt-in simply removes the coverage limit, preserving complete behavior
    # while still avoiding recursive/custom implementations that delegate back
    # to SelectionView.
    cached_state = _SelectionIndexState() if state is None else state
    return _cached_selected_index(
        selection,
        cached_state,
        position,
        allow_scan=allow_scan,
        sample_count=sample_count,
    )


def _cached_selected_index(
    selection: Selection,
    state: _SelectionIndexState,
    position: int,
    *,
    allow_scan: bool = False,
    sample_count: int | None = None,
) -> int:
    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if sample_count is None:
        sample_count = len(selection.universe)
    logical = operator.index(position)
    state.ensure_current_process()
    with state.lock:
        cached_length = len(state.indices)
        cached_covered = state.covered
        complete_waited = state.complete_waited
    if logical < 0:
        if complete_waited:
            logical += cached_length
        else:
            if not allow_scan and sample_count > _MAX_SELECTION_SCAN:
                raise RuntimeError(
                    "Selection.selected_index with a negative position would "
                    f"synchronously scan {sample_count} samples; pass "
                    "allow_scan=True for an explicit full scan."
                )
            logical += _cached_selected_length(
                selection,
                state,
                allow_scan=allow_scan,
                sample_count=sample_count,
            )
    if logical < 0:
        raise IndexError("selection index out of range")
    with state.lock:
        if logical < len(state.indices):
            return state.indices[logical]
        covered = state.covered
    scan_stop = _selection_scan_stop(
        sample_count,
        max(cached_covered, covered),
        allow_scan=allow_scan,
    )
    # If every row in the bounded prefix were selected, an ordinal at or past
    # the prefix boundary cannot be resolved without crossing the scan budget.
    if logical >= scan_stop and scan_stop < sample_count:
        raise RuntimeError(
            "Selection.selected_index would synchronously scan more than "
            f"{_MAX_SELECTION_SCAN} samples; pass allow_scan=True for an "
            "explicit full scan."
        )
    _fill_cached_selection(
        selection,
        state,
        logical + 1,
        max_covered=scan_stop,
    )
    if logical >= len(state.indices):
        if scan_stop < sample_count:
            raise RuntimeError(
                "Selection.selected_index would synchronously scan more than "
                f"{_MAX_SELECTION_SCAN} samples; pass allow_scan=True for an "
                "explicit full scan."
            )
        raise IndexError("selection index out of range")
    return state.indices[logical]


def _cached_selected_length(
    selection: Selection,
    state: _SelectionIndexState,
    *,
    wait: bool = True,
    allow_scan: bool = False,
    sample_count: int | None = None,
) -> int:
    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if sample_count is None:
        sample_count = len(selection.universe)
    state.ensure_current_process()
    with state.lock:
        complete_waited = state.complete_waited
        cached_length = len(state.indices)
        cached_covered = state.covered
    if (
        wait
        and not complete_waited
        and not allow_scan
        and sample_count > _MAX_SELECTION_SCAN
    ):
        raise RuntimeError(
            "Selection.__len__ would synchronously scan "
            f"{sample_count} samples; pass allow_scan=True for an explicit "
            "full scan."
        )
    with state.lock:
        if wait and not state.complete_waited:
            _wait_complete(selection)
            state.complete_waited = True
    scan_stop = _selection_scan_stop(
        sample_count,
        cached_covered,
        allow_scan=allow_scan,
    )
    _fill_cached_selection(
        selection,
        state,
        None,
        blocking=wait,
        max_covered=scan_stop,
    )
    if wait and scan_stop < sample_count:
        raise RuntimeError(
            "Selection.__len__ would synchronously scan more than "
            f"{_MAX_SELECTION_SCAN} samples; pass allow_scan=True for an "
            "explicit full scan."
        )
    return len(state.indices) if wait else max(cached_length, len(state.indices))


def _fill_cached_selection(
    selection: Selection,
    state: _SelectionIndexState,
    selected_count: int | None,
    *,
    blocking: bool = True,
    max_covered: int | None = None,
) -> None:
    state.ensure_current_process()
    with state.lock:
        sample_count = len(selection.universe)
        coverage_limit = (
            sample_count
            if max_covered is None
            else min(
                sample_count,
                max_covered,
            )
        )
        while state.covered < coverage_limit and (
            selected_count is None or len(state.indices) < selected_count
        ):
            position = state.covered
            if blocking:
                selected = _blocking_contains(selection, position)
            else:
                selected = selection.contains(position)
                if selected is None:
                    break
            if selected:
                state.indices.append(position)
            state.covered += 1


def _selected_index(selection: Selection, position: int) -> int:
    logical_position = operator.index(position)
    if logical_position < 0:
        logical_position += _selected_length(selection)
    if logical_position < 0:
        raise IndexError("selection index out of range")
    selected_position = 0
    for universe_index in range(len(selection.universe)):
        state = _blocking_contains(selection, universe_index)
        if state:
            if selected_position == logical_position:
                return universe_index
            selected_position += 1
    raise IndexError("selection index out of range")


def _sealed(value: object, name: str) -> bool:
    if isinstance(value, SegmentPartitioned):
        if not isinstance(value, GrowingSegmentPartitioned):
            return True
        follows_growth = value.follows_segment_growth
        if type(follows_growth) is not bool:
            raise TypeError(
                f"{name} follows_segment_growth must be a boolean when provided."
            )
        if not follows_growth:
            return True
    sealed = getattr(value, "sealed", None)
    if sealed is None:
        return True
    if type(sealed) is not bool:
        raise TypeError(f"{name} sealed must be a boolean when provided.")
    return sealed


def _selected_indices(selection: Selection) -> tuple[int, ...]:
    """Materialize exact membership with at most one blocking retry.

    Fixed mapped selections may have permanently absent target IDs.  Their
    ``contains`` result is already ``False`` for those rows even though their
    lifecycle is not ``sealed``; waiting for completion before inspecting the
    rows would therefore block forever.  Probe membership first and only wait
    when an unresolved decision is actually observed.
    """

    def collect() -> tuple[tuple[int, ...], int | None]:
        output: list[int] = []
        unresolved: int | None = None
        for universe_index in range(len(selection.universe)):
            state = selection.contains(universe_index)
            if state is None:
                if unresolved is None:
                    unresolved = universe_index
                continue
            if state:
                output.append(universe_index)
        return tuple(output), unresolved

    output, unresolved = collect()
    if unresolved is not None:
        _wait_complete(selection)
        output, unresolved = collect()
        if unresolved is not None:
            raise UnknownDecisionError(unresolved)
    return output


def _selected_length(selection: Selection) -> int:
    _wait_complete(selection)
    count = 0
    for universe_index in range(len(selection.universe)):
        state = selection.contains(universe_index)
        if state is None:
            raise UnknownDecisionError(universe_index)
        count += state
    return count


def _cached_materialized_indices(
    selection: Selection,
    state: _SelectionIndexState,
    *,
    allow_scan: bool,
    sample_count: int | None,
    cached_only: bool = False,
) -> tuple[int, ...] | None:
    state.ensure_current_process()
    with state.lock:
        if state.complete_waited:
            return tuple(state.indices)
    if cached_only:
        return None
    if not allow_scan and (sample_count is None or sample_count > _MAX_SELECTION_SCAN):
        return None
    try:
        _cached_selected_length(
            selection, state, allow_scan=allow_scan, sample_count=sample_count
        )
    except UnknownDecisionError:
        return None
    with state.lock:
        return tuple(state.indices)


def _materialized_selection_indices(
    selection: Selection,
    *,
    allow_scan: bool,
    sample_count: int | None = None,
    cached_only: bool = False,
) -> tuple[int, ...] | None:
    """Read indexes only when the selection exposes an already-built index.

    ``indices`` is a legacy duck-typed attribute and may itself perform a
    complete membership scan (``StaticSelection`` is one example).  The
    explicit ``resolved_indices`` contract and a completed shared index state
    are safe on arbitrarily large universes.  For other implementations defer
    to ``indices`` only for a small universe or an explicit scan opt-in.
    """

    if isinstance(selection, _MaterializedSelection):
        return selection._materialized_indices(
            allow_scan=allow_scan, sample_count=sample_count, cached_only=cached_only
        )

    if cached_only:
        return None

    if sample_count is None:
        try:
            sample_count = len(selection.universe)
        except (AttributeError, TypeError):
            sample_count = None
    if (
        not allow_scan
        and sample_count is not None
        and sample_count > _MAX_SELECTION_SCAN
    ):
        # Do not touch either legacy ``indices`` or ``resolved_indices`` on an
        # unbounded foreground path: either may be implemented as a full scan.
        return None

    resolved = getattr(selection, "resolved_indices", None)
    if resolved is not None and not isinstance(
        selection,
        (_LiveSelectionView, _AppendOnlyProjectedSelection),
    ):
        # A live selection's resolved prefix is not an exact index list.  Keep
        # its blocking ``indices`` implementation for the exact foreground
        # API; fixed index selections can safely expose their materialized
        # ``resolved_indices`` directly.
        if callable(resolved):
            resolved = resolved()
        values = tuple(cast(Iterable[int], resolved))
        if all(type(index) is int for index in values):
            return values

    try:
        indexed = getattr(selection, "indices")
        if callable(indexed):
            indexed = indexed()
        values = tuple(cast(Iterable[int], indexed))
    except (AttributeError, TypeError, UnknownDecisionError):
        return None
    if any(type(index) is not int for index in values):
        return None
    return values


def _indexed_selection_intersection(
    selections: Sequence[Selection],
    *,
    allow_scan: bool = False,
    sample_count: int | None = None,
) -> tuple[int, ...] | None:
    """Intersect selections from materialized sorted indexes when available."""

    if not selections:
        return ()
    materialized: list[tuple[int, ...]] = []
    for selection in selections:
        values = _materialized_selection_indices(
            selection,
            allow_scan=allow_scan,
            sample_count=sample_count,
        )
        if values is None:
            return None
        materialized.append(values)
    common = set(materialized[0])
    for values in materialized[1:]:
        common.intersection_update(values)
    return tuple(index for index in materialized[0] if index in common)


def _resolved_indexed_selection_intersection(
    selections: Sequence[Selection],
    *,
    allow_scan: bool = False,
    sample_count: int | None = None,
) -> tuple[int, ...] | None:
    """Intersect non-blocking resolved indexes when every input exposes them."""

    if not selections:
        return ()
    materialized: list[tuple[int, ...]] = []
    for selection in selections:
        if isinstance(selection, _BorrowedSelection):
            values = _resolved_selection_indices(
                selection.selection,
                allow_scan=allow_scan,
                sample_count=sample_count,
            )
            materialized.append(values)
            continue
        stored = (
            selection._materialized_indices(
                allow_scan=False, sample_count=sample_count, cached_only=True
            )
            if isinstance(selection, _MaterializedSelection)
            else None
        )
        if isinstance(stored, tuple) and all(type(index) is int for index in stored):
            materialized.append(stored)
            continue
        if (
            not allow_scan
            and sample_count is not None
            and sample_count > _MAX_SELECTION_SCAN
            and not isinstance(
                selection, (_LiveSelectionView, _AppendOnlyProjectedSelection)
            )
        ):
            # ``resolved_indices`` is optional and may itself materialize the
            # complete universe.  Defer to the caller's bounded fallback.
            return None
        indexes = getattr(selection, "resolved_indices", None)
        if indexes is None:
            return None
        if callable(indexes):
            indexes = indexes()
        values = tuple(cast(Iterable[int], indexes))
        if any(type(index) is not int for index in values):
            return None
        materialized.append(values)
    common = set(materialized[0])
    for values in materialized[1:]:
        common.intersection_update(values)
    return tuple(index for index in materialized[0] if index in common)


def _validated_resolved_length(value: object, universe: DatasetUniverse) -> int:
    if type(value) is not int or value < 0:
        raise TypeError("resolved_length() must return a non-negative integer.")
    if value > len(universe):
        raise ValueError("resolved_length() exceeds the universe length.")
    return value


def _require_resolved_scan(
    operation: str,
    *,
    sample_count: int,
    allow_scan: bool,
) -> None:
    """Reject an unbounded fallback used by a non-blocking query."""

    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if allow_scan or sample_count <= _MAX_SELECTION_SCAN:
        return
    raise RuntimeError(
        f"{operation} would synchronously scan {sample_count} samples; "
        "pass allow_scan=True for an explicit full scan."
    )


def _cached_resolved_length(
    selection: Selection,
    state: _SelectionIndexState,
    *,
    allow_scan: bool,
    sample_count: int,
) -> int:
    # A cached prefix is already available without touching unresolved
    # rows.  Do not extend it across a large universe on a foreground
    # ``resolved_length`` request; callers can opt into that explicit
    # scan through the owning SelectionView.
    state.ensure_current_process()
    with state.lock:
        complete_waited = state.complete_waited
        cached_length = len(state.indices)
    if (
        not complete_waited
        and not allow_scan
        and sample_count is not None
        and sample_count > _MAX_SELECTION_SCAN
    ):
        if not _sealed(selection, "selection"):
            return cached_length
        _require_resolved_scan(
            "SelectionView.resolved_length",
            sample_count=sample_count,
            allow_scan=allow_scan,
        )
    return _cached_selected_length(
        selection,
        state,
        wait=False,
        allow_scan=allow_scan,
        sample_count=sample_count,
    )


def _cached_resolved_indices(
    selection: Selection,
    state: _SelectionIndexState,
    *,
    allow_scan: bool,
    sample_count: int,
) -> tuple[int, ...]:
    cached_indexes: tuple[int, ...] = ()
    state.ensure_current_process()
    with state.lock:
        complete_waited = state.complete_waited
        cached_indexes = tuple(state.indices)
    if (
        not complete_waited
        and not allow_scan
        and sample_count is not None
        and sample_count > _MAX_SELECTION_SCAN
    ):
        if not _sealed(selection, "selection"):
            return cached_indexes
        _require_resolved_scan(
            "SelectionView.resolved_indices",
            sample_count=sample_count,
            allow_scan=allow_scan,
        )
    _fill_cached_selection(
        selection,
        state,
        None,
        blocking=False,
        max_covered=_selection_scan_stop(
            sample_count,
            len(cached_indexes),
            allow_scan=allow_scan,
        ),
    )
    return tuple(state.indices)


def _resolved_selection_length(
    selection: Selection,
    *,
    allow_scan: bool = False,
    sample_count: int | None = None,
) -> int:
    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if sample_count is None:
        sample_count = len(selection.universe)
    if isinstance(selection, _BorrowedSelection):
        return _resolved_selection_length(
            selection.selection,
            allow_scan=allow_scan,
            sample_count=sample_count,
        )
    method = getattr(selection, "resolved_length", None)
    if callable(method):
        return _validated_resolved_length(method(), selection.universe)
    if isinstance(selection, _ResolvedSelection):
        return selection._resolved_count(
            allow_scan=allow_scan, sample_count=sample_count
        )
    _require_resolved_scan(
        "SelectionView.resolved_length",
        sample_count=sample_count,
        allow_scan=allow_scan,
    )
    count = 0
    for universe_index in range(sample_count):
        state_value = selection.contains(universe_index)
        if state_value is None:
            break
        if state_value:
            count += 1
    return count


def _resolved_selection_indices(
    selection: Selection,
    *,
    allow_scan: bool = False,
    sample_count: int | None = None,
) -> tuple[int, ...]:
    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if sample_count is None:
        sample_count = len(selection.universe)
    if isinstance(selection, _BorrowedSelection):
        return _resolved_selection_indices(
            selection.selection,
            allow_scan=allow_scan,
            sample_count=sample_count,
        )
    stored = (
        selection._materialized_indices(
            allow_scan=False, sample_count=sample_count, cached_only=True
        )
        if isinstance(selection, _MaterializedSelection)
        else None
    )
    if isinstance(stored, tuple) and all(type(index) is int for index in stored):
        return stored
    if isinstance(selection, _ResolvedSelection):
        return selection._resolved_values(
            allow_scan=allow_scan, sample_count=sample_count
        )
    # ``resolved_indices`` is a duck-typed extension.  It is impossible to
    # tell whether an arbitrary implementation computes that property from a
    # persisted index or scans its whole universe, so keep the large default
    # path fail-fast.  The two built-in append-only implementations explicitly
    # guarantee a bounded prefix and remain eligible for this lookup.
    if (
        not allow_scan
        and sample_count > _MAX_SELECTION_SCAN
        and not isinstance(
            selection, (_LiveSelectionView, _AppendOnlyProjectedSelection)
        )
    ):
        resolved_length = getattr(selection, "resolved_length", None)
        if callable(resolved_length):
            count = _validated_resolved_length(
                resolved_length(),
                selection.universe,
            )
            if count <= _MAX_SELECTION_SCAN:
                return tuple(
                    selection.selected_index(position) for position in range(count)
                )
        raise RuntimeError(
            "SelectionView.resolved_indices would synchronously scan "
            f"{sample_count} samples; pass allow_scan=True for an explicit full scan."
        )

    indexes = getattr(selection, "resolved_indices", None)
    if indexes is not None:
        if callable(indexes):
            indexes = indexes()
        return tuple(cast(Iterable[int], indexes))
    resolved_length = getattr(selection, "resolved_length", None)
    if callable(resolved_length):
        count = _validated_resolved_length(resolved_length(), selection.universe)
        return tuple(selection.selected_index(position) for position in range(count))
    _require_resolved_scan(
        "SelectionView.resolved_indices",
        sample_count=sample_count,
        allow_scan=allow_scan,
    )
    output: list[int] = []
    for universe_index in range(sample_count):
        state_value = selection.contains(universe_index)
        if state_value is None:
            break
        if state_value:
            output.append(universe_index)
    return tuple(output)


def _blocking_contains(selection: Selection, universe_index: int) -> bool:
    state = selection.contains(universe_index)
    if state is not None:
        return state
    wait = getattr(selection, "wait_decision", None)
    if not callable(wait):
        raise UnknownDecisionError(universe_index)
    return bool(wait(universe_index))


def _wait_complete(selection: Selection) -> None:
    wait = getattr(selection, "wait_complete", None)
    if callable(wait):
        wait()


def _indexed_sample_positions(
    universe: DatasetUniverse,
    *,
    allow_scan: bool = False,
) -> dict[str, int] | None:
    """Return a complete explicit ID index without invoking scalar identity.

    Accessing ``universe.dataset`` is potentially a source preparation point
    for :class:`AnyDataset`.  Guard it before probing any of the optional
    index attributes so callers never accidentally pay an O(N) cold-start
    cost on a foreground lineage operation.
    """

    require_prepared(
        universe,
        "_indexed_sample_positions",
        allow_scan=allow_scan,
    )

    for name in (
        "sample_id_index",
        "sample_id_to_index",
        "_sample_id_index",
        "_sample_id_to_index",
    ):
        value = getattr(universe.dataset, name, None)
        if callable(value):
            value = value()
        if not isinstance(value, Mapping):
            continue
        positions: dict[str, int] = {}
        for sample_id, index in value.items():
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError("sample-id index keys must be non-empty strings.")
            if type(index) is not int or index < 0 or index >= len(universe):
                raise ValueError("sample-id index positions must be valid integers.")
            if sample_id in positions:
                raise ValueError(
                    f"duplicate sample_id {sample_id!r} in universe index."
                )
            positions[sample_id] = index
        if len(positions) != len(universe) or set(positions.values()) != set(
            range(len(universe))
        ):
            raise ValueError("sample-id index must cover the complete universe.")
        return positions
    return None


def _sample_positions(
    universe: DatasetUniverse,
    *,
    allow_scan: bool = False,
) -> dict[str, int]:
    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    # This guard must precede ``_indexed_sample_positions``: that helper
    # intentionally reads optional metadata through ``universe.dataset``.
    require_prepared(universe, "_sample_positions", allow_scan=allow_scan)
    indexed = _indexed_sample_positions(universe, allow_scan=allow_scan)
    if indexed is not None:
        return indexed
    sample_count = len(universe)
    if not allow_scan and sample_count > _MAX_LINEAGE_REBASE_SCAN:
        raise RuntimeError(
            "sample-id lineage lookup would scan the complete universe; "
            "provide a sample-id index or pass allow_scan=True."
        )
    positions: dict[str, int] = {}
    for index in range(sample_count):
        sample_id = universe.sample_id(index)
        if sample_id in positions:
            raise ValueError(f"duplicate sample_id {sample_id!r} in target universe.")
        positions[sample_id] = index
    return positions


def _lookup_sample_positions(
    universe: DatasetUniverse,
    sample_ids: Sequence[str],
    *,
    allow_scan: bool = False,
) -> dict[str, int] | None:
    """Resolve a requested ID set through an explicit bounded lookup API."""

    require_prepared(
        universe,
        "_lookup_sample_positions",
        allow_scan=allow_scan,
    )
    result = universe.lookup_sample_ids(sample_ids)
    if result is None:
        return None
    if not isinstance(result, Mapping):
        raise TypeError("sample-id lookup must return a mapping or None.")
    positions: dict[str, int] = {}
    requested = set(sample_ids)
    for sample_id, index in result.items():
        if sample_id not in requested:
            raise ValueError("sample-id lookup returned an unexpected ID.")
        if type(index) is not int or index < 0 or index >= len(universe):
            raise ValueError("sample-id lookup returned an invalid position.")
        previous = positions.get(sample_id)
        if previous is not None and previous != index:
            raise ValueError(f"sample-id lookup returned conflicting {sample_id!r}.")
        positions[sample_id] = index
    if len(set(positions.values())) != len(positions):
        raise ValueError("sample-id lookup returned duplicate positions.")
    return positions


def _ordered_sample_ids(positions: Mapping[str, int]) -> tuple[str, ...]:
    return tuple(
        sample_id
        for sample_id, _index in sorted(positions.items(), key=lambda item: item[1])
    )


def rebase_selection(
    selection: Selection,
    universe: DatasetUniverse,
    *,
    allow_scan: bool = False,
) -> Selection:
    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if universe is selection.universe:
        return selection
    # Validate both physical universes before the first length or ID-index
    # access below.  Without this, a cold ``AnyDataset`` can be prepared while
    # merely checking lineage cardinality, bypassing the bounded scan guard.
    require_prepared(
        selection.universe,
        "rebase_selection",
        allow_scan=allow_scan,
    )
    require_prepared(
        universe,
        "rebase_selection",
        allow_scan=allow_scan,
    )
    if len(selection.universe) != len(universe):
        raise ValueError("universes do not have one-to-one sample lineage.")
    target_positions = _sample_positions(universe, allow_scan=allow_scan)
    target_ids = _ordered_sample_ids(target_positions)
    source_positions = _indexed_sample_positions(
        selection.universe,
        allow_scan=allow_scan,
    )
    if source_positions is None:
        if allow_scan or len(selection.universe) <= _MAX_LINEAGE_REBASE_SCAN:
            source_positions = _sample_positions(
                selection.universe,
                allow_scan=allow_scan,
            )
        else:
            source_positions = _lookup_sample_positions(
                selection.universe,
                target_ids,
                allow_scan=allow_scan,
            )
            if source_positions is None:
                raise RuntimeError(
                    "rebasing a large selection requires a sample-id index; "
                    "pass allow_scan=True for an explicit full scan."
                )
            if len(source_positions) != len(target_ids):
                raise ValueError("universes do not have one-to-one sample lineage.")
    source_indices: list[int] = []
    seen: set[int] = set()
    for target_index, sample_id in enumerate(target_ids):
        try:
            source_index = source_positions[sample_id]
        except KeyError as exc:
            raise ValueError(
                f"source universe is missing sample_id {sample_id!r}."
            ) from exc
        if source_index in seen:
            raise ValueError("universes do not have one-to-one sample lineage.")
        seen.add(source_index)
        source_indices.append(source_index)
    if len(seen) != len(selection.universe):
        raise ValueError("universes do not have one-to-one sample lineage.")
    return _LineageSelection(selection, universe, tuple(source_indices))


def project_selection(
    selection: Selection,
    universe: DatasetUniverse,
    *,
    allow_scan: bool = False,
) -> Selection:
    """Rebase onto a target subset while preserving exact sample lineage."""

    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if universe is selection.universe:
        return selection
    # As in ``rebase_selection``, make preparation an explicit operation before
    # probing lengths or optional sample-ID indexes.
    require_prepared(
        selection.universe,
        "project_selection",
        allow_scan=allow_scan,
    )
    require_prepared(
        universe,
        "project_selection",
        allow_scan=allow_scan,
    )
    target_positions = _sample_positions(universe, allow_scan=allow_scan)
    target_ids = _ordered_sample_ids(target_positions)
    source_positions = _indexed_sample_positions(
        selection.universe,
        allow_scan=allow_scan,
    )
    if source_positions is None:
        if allow_scan or len(selection.universe) <= _MAX_LINEAGE_REBASE_SCAN:
            source_positions = _sample_positions(
                selection.universe,
                allow_scan=allow_scan,
            )
        else:
            source_positions = _lookup_sample_positions(
                selection.universe,
                target_ids,
                allow_scan=allow_scan,
            )
            if source_positions is None:
                raise RuntimeError(
                    "projecting a large selection requires a sample-id index; "
                    "pass allow_scan=True for an explicit full scan."
                )
    source_indices: list[int] = []
    seen: set[int] = set()
    for target_index, sample_id in enumerate(target_ids):
        try:
            source_index = source_positions[sample_id]
        except KeyError as exc:
            raise ValueError(
                f"source universe is missing sample_id {sample_id!r}."
            ) from exc
        if source_index in seen:
            raise ValueError("target universe does not have unique sample lineage.")
        seen.add(source_index)
        source_indices.append(source_index)
    return _LineageSelection(selection, universe, tuple(source_indices))


def _position(index: int, length: int) -> int:
    position = operator.index(index)
    if position < 0:
        position += length
    if position < 0 or position >= length:
        raise IndexError("universe index out of range")
    return position


__all__ = [
    "DecisionSet",
    "project_selection",
    "rebase_selection",
    "Selection",
    "SelectionView",
    "StaticSelection",
    "UnknownDecisionError",
]
