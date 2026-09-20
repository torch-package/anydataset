from __future__ import annotations

from collections.abc import Iterator, Sequence
from types import TracebackType

import pytest

from anydataset.dataset.abc import MapStyleABC
from anydataset.dataset._shuffle import planned_shuffle_length, shuffle_prefix
from anydataset.dataset.universe import DatasetUniverse
from anydataset.dataset.view import (
    _AppendOnlyProjectedSelection,
    DecisionSet,
    _LiveSelectionView,
    rebase_selection,
    Selection,
    SelectionView,
    UnknownDecisionError,
)
from anydataset.dataset.selection import IndexSelection
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample


import numpy as np
from anydataset.dataset.metadata import Column, Field, Metadata

KEY = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM, "num_frames")


class _Dataset(MapStyleABC):
    def __init__(
        self,
        values: Sequence[int],
        sample_ids: Sequence[str],
        *,
        global_offset: int = 0,
    ) -> None:
        self.values = tuple(values)
        self._sample_ids = tuple(sample_ids)
        self.global_offset = global_offset

    @property
    def metadata(self):
        return Metadata.from_columns(
            (Field(KEY),), {KEY: Column(np.asarray(self.values))}
        )

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: self.values[index]}
            )
        }

    def sample_id(self, index: int) -> str:
        return self._sample_ids[index]

    def global_index(self, index: int) -> int:
        return self.global_offset + index

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        del seed, epoch
        if num_replicas != 1 or rank != 0:
            raise AssertionError("selection must request the complete ordering")
        groups = ((2, 3), (0, 1)) if shuffle else ((0, 1), (2, 3))
        sample_count = planned_shuffle_length(len(self))
        yield from (
            tuple(index for index in group if index < sample_count) for group in groups
        )


class _CountingDataset(_Dataset):
    def __init__(self, values: Sequence[int], sample_ids: Sequence[str]) -> None:
        super().__init__(values, sample_ids)
        self.length_calls = 0
        self.sealed = False

    def __len__(self) -> int:
        self.length_calls += 1
        return super().__len__()


class _PlanningDataset(_Dataset):
    def __init__(
        self,
        values: Sequence[int],
        sample_ids: Sequence[str],
        *,
        planned_count: int,
    ) -> None:
        super().__init__(values, sample_ids)
        self.planned_count = planned_count
        self.wait_calls: list[tuple[int, float | None]] = []

    def _planning_length(self) -> int:
        return self.planned_count

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        self.wait_calls.append((count, timeout))


class _BatchCountingDataset(_CountingDataset):
    def __init__(self, values: Sequence[int], sample_ids: Sequence[str]) -> None:
        super().__init__(values, sample_ids)
        self.scalar_identity_calls = 0
        self.identity_batches: list[tuple[int, ...]] = []

    def sample_id(self, index: int) -> str:
        self.scalar_identity_calls += 1
        return super().sample_id(index)

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        positions = tuple(indexes)
        self.identity_batches.append(positions)
        return tuple(self._sample_ids[index] for index in positions)


class _IdentityCountingDataset(_Dataset):
    def __init__(
        self,
        values: Sequence[int],
        sample_ids: Sequence[str],
        *,
        indexed: bool = False,
    ) -> None:
        super().__init__(values, sample_ids)
        self.sample_id_calls = 0
        if indexed:
            self.sample_id_index = {
                sample_id: index for index, sample_id in enumerate(self._sample_ids)
            }

    def sample_id(self, index: int) -> str:
        self.sample_id_calls += 1
        return super().sample_id(index)


class _ClosableDataset(_Dataset):
    def __init__(self, values: Sequence[int], sample_ids: Sequence[str]) -> None:
        super().__init__(values, sample_ids)
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        if self.close_calls > 1:
            raise AssertionError("dataset must be closed exactly once")


class _ContextDataset(_ClosableDataset):
    def __init__(self, values: Sequence[int], sample_ids: Sequence[str]) -> None:
        super().__init__(values, sample_ids)
        self.exit_calls: list[
            tuple[
                type[BaseException] | None, BaseException | None, TracebackType | None
            ]
        ] = []

    def __enter__(self) -> _ContextDataset:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.exit_calls.append((exc_type, exc, traceback))
        self.close()


class _DeferredSelection:
    def __init__(
        self,
        universe: DatasetUniverse,
        decisions: Sequence[bool],
    ) -> None:
        self._universe = universe
        self._decisions = tuple(decisions)
        self._ready: set[int] = set()
        self.decision_waits: list[int] = []
        self.complete_waits = 0

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    def contains(self, universe_index: int) -> bool | None:
        if universe_index not in self._ready:
            return None
        return self._decisions[universe_index]

    def selected_index(self, position: int) -> int:
        return SelectionView(self.universe, (self,)).selected_index(position)

    def __len__(self) -> int:
        return len(SelectionView(self.universe, (self,)))

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)

    def wait_decision(self, universe_index: int) -> bool:
        self.decision_waits.append(universe_index)
        self._ready.add(universe_index)
        return self._decisions[universe_index]

    def wait_complete(self) -> None:
        self.complete_waits += 1
        self._ready.update(range(len(self.universe)))


class _ClosableSelection(_DeferredSelection):
    def __init__(
        self,
        universe: DatasetUniverse,
        decisions: Sequence[bool],
    ) -> None:
        super().__init__(universe, decisions)
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1
        if self.close_calls > 1:
            raise AssertionError("selection must be closed exactly once")


class _CountingSelection:
    def __init__(
        self,
        universe: DatasetUniverse,
        decisions: Sequence[bool],
    ) -> None:
        self._universe = universe
        self._decisions = tuple(decisions)
        self.contains_calls = 0

    @property
    def universe(self) -> DatasetUniverse:
        return self._universe

    @property
    def sealed(self) -> bool:
        return True

    def contains(self, universe_index: int) -> bool:
        self.contains_calls += 1
        return self._decisions[universe_index]

    def selected_index(self, position: int) -> int:
        return SelectionView(self.universe, (self,)).selected_index(position)

    def __len__(self) -> int:
        return sum(self._decisions)

    def rebase(self, universe: DatasetUniverse) -> Selection:
        return rebase_selection(self, universe)


class _IndexedCountingSelection(_CountingSelection):
    def __init__(
        self,
        universe: DatasetUniverse,
        decisions: Sequence[bool],
    ) -> None:
        super().__init__(universe, decisions)
        self._indices = tuple(
            index for index, selected in enumerate(self._decisions) if selected
        )
        self.selected_index_calls = 0

    def selected_index(self, position: int) -> int:
        self.selected_index_calls += 1
        return self._indices[position]

    def __len__(self) -> int:
        return len(self._indices)

    def resolved_length(self) -> int:
        return len(self)


class _ScanningSelection(_CountingSelection):
    """Selection whose exact cardinality/index lookup scans its universe."""

    def __init__(
        self,
        universe: DatasetUniverse,
        decisions: Sequence[bool],
    ) -> None:
        super().__init__(universe, decisions)
        self.length_calls = 0

    def __len__(self) -> int:
        self.length_calls += 1
        return sum(self.contains(index) for index in range(len(self.universe)))

    def selected_index(self, position: int) -> int:
        logical = position if position >= 0 else len(self) + position
        for index in range(len(self.universe)):
            if self.contains(index):
                if logical == 0:
                    return index
                logical -= 1
        raise IndexError("selection index out of range")


class _ResolvedIndicesScanningSelection(_ScanningSelection):
    """Selection whose optional resolved index accessor would scan eagerly."""

    @property
    def resolved_indices(self) -> tuple[int, ...]:
        # The property intentionally mirrors a third-party duck-typed
        # implementation that materializes its answer from every row.
        return tuple(
            index for index in range(len(self.universe)) if self.contains(index)
        )


class _UnsealedMappedSelection(_CountingSelection):
    """Finite ID-mapped selection with permanently absent target rows."""

    @property
    def sealed(self) -> bool:
        return False

    def wait_decision(self, universe_index: int) -> bool:
        return self.contains(universe_index)

    def wait_complete(self) -> None:
        raise AssertionError("fixed mapped selections must not wait globally")


def _value(sample: Sample) -> int:
    return sample[Role.DEFAULT, Modality.AUDIO].views[AudioView.WAVEFORM]


def _shuffled(view: SelectionView, rank: int) -> tuple[int, ...]:
    return tuple(
        index
        for group in view._shuffle(
            shuffle=True,
            seed=0,
            epoch=0,
            num_replicas=2,
            rank=rank,
        )
        for index in group
    )


def test_universe_delegates_payload_identity_cost_and_shuffle() -> None:
    universe = DatasetUniverse(
        _Dataset((10, 20, 30, 40), ("a", "b", "c", "d"), global_offset=100)
    )

    assert _value(universe[1]) == 20
    assert universe.sample_id(1) == "b"
    assert universe.global_index(1) == 101
    assert universe.metadata[1][KEY] == 20
    assert tuple(
        tuple(group)
        for group in universe._shuffle(
            shuffle=True,
            seed=0,
            epoch=0,
            num_replicas=1,
            rank=0,
        )
    ) == ((2, 3), (0, 1))


def test_universe_delegates_setup_prefix_and_wait() -> None:
    dataset = _PlanningDataset((10, 20), ("a", "b"), planned_count=4)
    universe = DatasetUniverse(dataset)

    assert universe._planning_length() == 4
    universe.wait_until(4, timeout=1.0)

    assert dataset.wait_calls == [(4, 1.0)]


def test_universe_batch_reads_positive_indexes_without_length_refresh() -> None:
    dataset = _CountingDataset((10, 20, 30), ("a", "b", "c"))
    universe = DatasetUniverse(dataset)

    values = universe.__getitems__((2, 0, 2))
    assert [_value(sample) for sample in values] == [30, 10, 30]
    assert dataset.length_calls == 0

    values = universe.__getitems__((-1, 0))
    assert [_value(sample) for sample in values] == [30, 10]
    assert dataset.length_calls == 1

    with pytest.raises(IndexError):
        universe.__getitems__((3,))


def test_universe_batch_identity_uses_optional_protocol_and_scalar_fallback() -> None:
    batched = _BatchCountingDataset((10, 20, 30), ("a", "b", "c"))
    universe = DatasetUniverse(batched)

    assert universe.sample_ids((2, 0, 2)) == ("c", "a", "c")
    assert batched.length_calls == 0
    assert batched.identity_batches == [(2, 0, 2)]
    assert batched.scalar_identity_calls == 0

    scalar = DatasetUniverse(_Dataset((10, 20), ("a", "b")))
    assert scalar.sample_ids((1, 0, 1)) == ("b", "a", "b")


def test_fixed_and_live_selection_batch_identity_remaps_once() -> None:
    dataset = _BatchCountingDataset((10, 20, 30, 40), ("a", "b", "c", "d"))
    universe = DatasetUniverse(dataset)
    selected = DecisionSet(universe, (True, False, True, True)).select(True)
    fixed = SelectionView(universe, (selected,))
    live = _LiveSelectionView(universe, (selected,), resources=(universe, selected))

    assert fixed.sample_ids((1, 0, 1)) == ("c", "a", "c")
    after_open = dataset.length_calls
    assert live.sample_ids((1, 0, 1)) == ("c", "a", "c")
    assert dataset.length_calls == after_open
    assert dataset.identity_batches[-2:] == [(2, 0, 2), (2, 0, 2)]
    assert dataset.scalar_identity_calls == 0


@pytest.mark.parametrize(
    ("timeout", "poll_interval", "message"),
    (
        (float("nan"), 0.1, "timeout.*finite"),
        (True, 0.1, "timeout.*number"),
        (-1, 0.1, "timeout.*non-negative"),
        (None, float("inf"), "poll_interval.*finite"),
        (None, False, "poll_interval.*number"),
        (None, 0, "poll_interval.*positive"),
    ),
)
def test_live_selection_rejects_invalid_wait_options(
    timeout: float | None,
    poll_interval: float,
    message: str,
) -> None:
    universe = DatasetUniverse(_Dataset((10,), ("a",)))
    selected = DecisionSet(universe, (True,)).select(True)

    with pytest.raises((TypeError, ValueError), match=message):
        _LiveSelectionView(
            universe,
            (selected,),
            resources=(universe, selected),
            timeout=timeout,
            poll_interval=poll_interval,
        )


def test_universe_context_exit_and_close_share_one_ownership_claim() -> None:
    dataset = _ContextDataset((10,), ("a",))
    universe = DatasetUniverse(dataset)
    error = RuntimeError("context failed")

    with pytest.raises(RuntimeError, match="context failed"):
        with universe:
            raise error
    universe.close()

    assert dataset.close_calls == 1
    assert len(dataset.exit_calls) == 1
    exc_type, exc, traceback = dataset.exit_calls[0]
    assert exc_type is RuntimeError
    assert exc is error
    assert traceback is not None


def test_selection_view_intersects_ordered_static_selections() -> None:
    universe = DatasetUniverse(
        _Dataset((10, 20, 30, 40), ("a", "b", "c", "d"), global_offset=100)
    )
    language = DecisionSet(universe, ("ok", "ok", "bad", "ok")).select("ok")
    quality = DecisionSet(universe, ("bad", "ok", "ok", "ok")).select("ok")
    view = SelectionView(universe, (language, quality))

    assert view.selections == (language, quality)
    assert view.indices == (1, 3)
    assert view.universe_index(0) == 1
    assert view.universe_index(-1) == 3
    assert [_value(sample) for sample in view] == [20, 40]
    assert view.global_index(0) == 101
    assert view.metadata[1][KEY] == 40

    first = _shuffled(view, 0)
    second = _shuffled(view, 1)
    assert set(first).isdisjoint(second)
    assert set(first) | set(second) == {0, 1}


def test_multi_selection_does_not_wait_forever_for_absent_mapped_ids() -> None:
    universe = DatasetUniverse(_Dataset((10, 20, 30), ("a", "b", "c")))
    mapped = _UnsealedMappedSelection(universe, (True, False, True))
    other = IndexSelection(universe, (0, 2))
    view = SelectionView(universe, (mapped, other))

    assert view.indices == (0, 2)


def test_large_selection_view_rejects_implicit_full_scans() -> None:
    count = 4097
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = _ScanningSelection(
        universe,
        tuple(index % 2 == 0 for index in range(count)),
    )
    view = SelectionView(universe, (selection,))

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        len(view)
    with pytest.raises(RuntimeError, match="allow_scan=True"):
        _ = view.indices
    with pytest.raises(RuntimeError, match="allow_scan=True"):
        next(
            view._shuffle(
                shuffle=True,
                seed=0,
                epoch=0,
                num_replicas=1,
                rank=0,
            )
        )

    # The guard must fire before asking a potentially scanning selection for
    # either its length or one of its selected indexes.
    assert selection.length_calls == 0
    assert selection.contains_calls == 0


def test_large_scalar_selection_lookup_rejects_tail_scan() -> None:
    count = 10_000
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = _ScanningSelection(
        universe,
        (False,) * (count - 1) + (True,),
    )
    view = SelectionView(universe, (selection,))

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        view.selected_index(0)

    assert selection.contains_calls == 4096


def test_large_scalar_selection_lookup_allows_explicit_scan() -> None:
    count = 10_000
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = _ScanningSelection(
        universe,
        (False,) * (count - 1) + (True,),
    )
    view = SelectionView(universe, (selection,))

    assert view.selected_index(0, allow_scan=True) == count - 1
    assert selection.contains_calls == count


def test_scalar_selection_cache_hit_skips_large_scan_guard() -> None:
    count = 10_000
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = DecisionSet(
        universe,
        (False,) * (count - 1) + (True,),
    ).select(True)
    view = SelectionView(universe, (selection,))

    assert view.selected_index(0, allow_scan=True) == count - 1
    assert view.selected_index(0) == count - 1


def test_large_multi_selection_scalar_lookup_is_bounded() -> None:
    count = 10_000
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    first = _ScanningSelection(
        universe,
        (False,) * (count - 1) + (True,),
    )
    second = _ScanningSelection(universe, tuple(True for _ in range(count)))
    view = SelectionView(universe, (first, second))

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        view.selected_index(0)

    assert first.contains_calls == 4096
    assert second.contains_calls <= 4096

    assert view.selected_index(0, allow_scan=True) == count - 1


def test_large_multi_selection_negative_cache_hit_is_exact() -> None:
    count = 10_000
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    first = IndexSelection(universe, (count - 2, count - 1))
    second = IndexSelection(universe, (count - 1,))
    view = SelectionView(universe, (first, second))

    assert view.selected_index(-1) == count - 1


def test_append_only_projected_scalar_lookup_is_bounded() -> None:
    count = 10_000
    ids = tuple(f"sample-{index}" for index in range(count))
    source = DatasetUniverse(_Dataset(tuple(range(count)), ids))
    target = DatasetUniverse(_Dataset(tuple(range(count)), ids))
    selection = DecisionSet(
        source,
        (False,) * (count - 1) + (True,),
    ).select(True)
    projected = _AppendOnlyProjectedSelection(
        selection,
        target,
        poll_interval=0.001,
    )

    with pytest.raises(IndexError):
        projected.selected_index(0)
    with pytest.raises(IndexError):
        projected.selected_index(0, allow_scan=True)
    projected.refresh()
    assert projected.selected_index(0) == count - 1


def test_large_intersection_rejects_implicit_full_scans() -> None:
    count = 4097
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    first = _ScanningSelection(universe, tuple(True for _ in range(count)))
    second = _ScanningSelection(universe, tuple(True for _ in range(count)))
    view = SelectionView(universe, (first, second))

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        len(view)
    with pytest.raises(RuntimeError, match="allow_scan=True"):
        _ = view.indices

    assert first.length_calls == 0
    assert first.contains_calls == 0
    assert second.length_calls == 0
    assert second.contains_calls == 0


def test_large_resolved_queries_reject_unindexed_fallback_scans() -> None:
    count = 4097
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = _ScanningSelection(
        universe,
        tuple(index % 2 == 0 for index in range(count)),
    )
    view = SelectionView(universe, (selection,))

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        view.resolved_length()
    with pytest.raises(RuntimeError, match="allow_scan=True"):
        _ = view.resolved_indices

    assert selection.contains_calls == 0


def test_large_resolved_index_property_is_not_probed_implicitly() -> None:
    count = 4097
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = _ResolvedIndicesScanningSelection(
        universe,
        tuple(index % 2 == 0 for index in range(count)),
    )
    view = SelectionView(universe, (selection,))

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        _ = view.resolved_indices

    assert selection.contains_calls == 0


def test_large_static_resolved_queries_do_not_materialize_a_full_index() -> None:
    count = 4097
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = DecisionSet(
        universe,
        tuple(True for _ in range(count)),
    ).select(True)
    view = SelectionView(universe, (selection,))

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        view.resolved_length()
    with pytest.raises(RuntimeError, match="allow_scan=True"):
        _ = view.resolved_indices


def test_selection_view_allow_scan_enables_large_exact_operations() -> None:
    count = 4097
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = _ScanningSelection(
        universe,
        tuple(index % 2 == 0 for index in range(count)),
    )
    view = SelectionView(universe, (selection,), allow_scan=True)

    assert len(view) == (count + 1) // 2
    assert view.indices == tuple(range(0, count, 2))
    groups = tuple(
        tuple(group)
        for group in view._shuffle(
            shuffle=False,
            seed=0,
            epoch=0,
            num_replicas=1,
            rank=0,
        )
    )
    assert groups[0] == (0,)


def test_selection_view_allow_scan_reaches_private_static_index_cache() -> None:
    count = 5_000
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    # Keep the permission on the owning view only.  The view must not invoke
    # StaticSelection.indices/__len__ with their default bounded policy.
    selection = DecisionSet(
        universe,
        tuple(index % 2 == 0 for index in range(count)),
    ).select(True)
    view = SelectionView(universe, (selection,), allow_scan=True)

    assert len(view) == (count + 1) // 2
    assert view.indices == tuple(range(0, count, 2))
    assert view.resolved_length() == (count + 1) // 2


@pytest.mark.parametrize("operation", ("rebase", "project"))
def test_selection_view_allow_scan_reaches_borrowed_lineage_length(
    operation: str,
) -> None:
    count = 5_000
    source = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    target = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = DecisionSet(
        source,
        tuple(index % 2 == 0 for index in range(count)),
    ).select(True)
    view = SelectionView(source, (selection,), allow_scan=True)

    projected = getattr(view, operation)(target)

    assert len(projected) == (count + 1) // 2


def test_large_index_selection_view_uses_materialized_indexes_without_scan() -> None:
    count = 100_000
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selection = IndexSelection(universe, (1, count - 1))
    view = SelectionView(universe, (selection,))

    assert len(view) == 2
    assert view.indices == (1, count - 1)


def test_unknown_decision_is_not_rejection() -> None:
    universe = DatasetUniverse(_Dataset((10, 20, 30), ("a", "b", "c")))
    selection = DecisionSet(universe, ("ok", None, "bad")).select("ok")
    view = SelectionView(universe, (selection,))

    assert selection.contains(0) is True
    assert selection.contains(1) is None
    assert selection.contains(2) is False
    assert view.universe_index(0) == 0
    with pytest.raises(UnknownDecisionError, match="universe index 1"):
        view.universe_index(1)
    with pytest.raises(UnknownDecisionError, match="universe index 1"):
        len(view)


def test_resolved_selection_cardinality_never_waits_for_completion() -> None:
    universe = DatasetUniverse(_Dataset((10, 20, 30), ("a", "b", "c")))
    pending = _DeferredSelection(universe, (True, False, True))
    view = SelectionView(universe, (pending,))

    assert view.resolved_length() == 0
    assert view.resolved_indices == ()
    assert pending.complete_waits == 0

    pending.wait_decision(0)

    assert view.resolved_length() == 1
    assert view.resolved_indices == (0,)
    assert pending.complete_waits == 0


def test_false_in_intersection_dominates_unknown() -> None:
    universe = DatasetUniverse(_Dataset((10, 20), ("a", "b")))
    pending = DecisionSet(universe, (None, "ok")).select("ok")
    rejected = DecisionSet(universe, ("bad", "ok")).select("ok")
    view = SelectionView(universe, (pending, rejected))

    assert view.contains(0) is False
    assert view.indices == (1,)


def test_one_to_one_rebase_uses_sample_lineage_not_dense_position() -> None:
    source = DatasetUniverse(_Dataset((10, 20, 30, 40), ("a", "b", "c", "d")))
    target = DatasetUniverse(
        _Dataset((300, 100, 400, 200), ("c", "a", "d", "b"), global_offset=50)
    )
    selected = DecisionSet(source, ("bad", "ok", "bad", "ok")).select("ok")

    rebased = SelectionView(source, (selected,)).rebase(target)

    assert rebased.universe is target
    assert rebased.indices == (2, 3)
    assert [_value(sample) for sample in rebased] == [400, 200]
    assert rebased.global_index(0) == 52


def test_large_rebase_rejects_unindexed_identity_scan() -> None:
    count = 4097
    ids = tuple(f"sample-{index}" for index in range(count))
    source_dataset = _IdentityCountingDataset(tuple(range(count)), ids)
    target_dataset = _IdentityCountingDataset(tuple(range(count)), ids[::-1])
    source = DatasetUniverse(source_dataset)
    target = DatasetUniverse(target_dataset)
    selected = DecisionSet(source, tuple(True for _ in range(count))).select(True)

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        SelectionView(source, (selected,)).rebase(target)

    assert source_dataset.sample_id_calls == 0
    assert target_dataset.sample_id_calls == 0


def test_large_project_rejects_unindexed_source_without_identity_scan() -> None:
    count = 4097
    source_ids = tuple(f"sample-{index}" for index in range(count))
    source_dataset = _IdentityCountingDataset(tuple(range(count)), source_ids)
    target_dataset = _IdentityCountingDataset(
        (0, count - 1),
        (source_ids[0], source_ids[-1]),
    )
    source = DatasetUniverse(source_dataset)
    target = DatasetUniverse(target_dataset)
    selected = DecisionSet(source, tuple(True for _ in range(count))).select(True)

    with pytest.raises(RuntimeError, match="allow_scan=True"):
        SelectionView(source, (selected,)).project(target)

    assert source_dataset.sample_id_calls == 0


def test_large_rebase_uses_complete_identity_indexes() -> None:
    count = 4097
    ids = tuple(f"sample-{index}" for index in range(count))
    source_dataset = _IdentityCountingDataset(
        tuple(range(count)),
        ids,
        indexed=True,
    )
    target_dataset = _IdentityCountingDataset(
        tuple(range(count)),
        ids[::-1],
        indexed=True,
    )
    source = DatasetUniverse(source_dataset)
    target = DatasetUniverse(target_dataset)
    selected = DecisionSet(
        source, tuple(index % 2 == 0 for index in range(count))
    ).select(True)

    rebased = SelectionView(source, (selected,)).rebase(target)

    assert source_dataset.sample_id_calls == 0
    assert target_dataset.sample_id_calls == 0
    assert rebased.universe is target
    assert rebased.universe_index(0) == 0


def test_live_projection_rejects_sample_lineage_reordering() -> None:
    source = DatasetUniverse(_Dataset((10, 20), ("a", "b")))
    target = DatasetUniverse(_Dataset((100, 200), ("a", "replacement")))
    selected = DecisionSet(source, (True, True)).select(True)

    with pytest.raises(ValueError, match="sample_id order changed"):
        _LiveSelectionView.projected(selected, target)


def test_prefix_projection_validates_only_selected_rows_when_read() -> None:
    source_dataset = _BatchCountingDataset(
        (10, 20, 30, 40),
        ("a", "b", "c", "d"),
    )
    target_dataset = _BatchCountingDataset(
        (100, 200, 300),
        ("a", "b", "c"),
    )
    source = DatasetUniverse(source_dataset)
    target = DatasetUniverse(target_dataset)
    selected = DecisionSet(source, (True, False, True, True)).select(True)

    projected = SelectionView(source, (selected,)).project_prefix(target)

    assert len(projected) == 2
    assert source_dataset.scalar_identity_calls == 0
    assert target_dataset.scalar_identity_calls == 0
    assert _value(projected[1]) == 300
    assert source_dataset.scalar_identity_calls == 1
    assert target_dataset.scalar_identity_calls == 1
    assert projected.sample_id(0) == "a"
    assert source_dataset.scalar_identity_calls == 2
    assert target_dataset.scalar_identity_calls == 3


def test_prefix_projection_reports_accessed_lineage_mismatch() -> None:
    source = DatasetUniverse(_Dataset((10, 20), ("a", "b")))
    target = DatasetUniverse(_Dataset((100, 200), ("a", "replacement")))
    selected = DecisionSet(source, (False, True)).select(True)
    projected = SelectionView(source, (selected,)).project_prefix(target)

    assert len(projected) == 1
    with pytest.raises(ValueError, match="sample_id order changed at position 1"):
        projected[0]


def test_prefix_projection_can_trust_external_lineage_contract() -> None:
    source_dataset = _BatchCountingDataset((10, 20), ("a", "b"))
    target_dataset = _BatchCountingDataset((100, 200), ("a", "replacement"))
    source = DatasetUniverse(source_dataset)
    target = DatasetUniverse(target_dataset)
    selected = DecisionSet(source, (False, True)).select(True)

    projected = SelectionView(source, (selected,)).project_prefix(
        target,
        validate=False,
    )

    assert len(projected) == 1
    assert _value(projected[0]) == 200
    assert source_dataset.scalar_identity_calls == 0
    assert target_dataset.scalar_identity_calls == 0


def test_prefix_projection_rejects_longer_target() -> None:
    source = DatasetUniverse(_Dataset((10,), ("a",)))
    target = DatasetUniverse(_Dataset((100, 200), ("a", "b")))
    selected = DecisionSet(source, (True,)).select(True)

    with pytest.raises(ValueError, match="cannot be longer"):
        SelectionView(source, (selected,)).project_prefix(target)


def test_live_selection_reuses_cached_prefix_for_scalar_and_batch_reads() -> None:
    dataset = _CountingDataset((10, 20, 30, 40), ("a", "b", "c", "d"))
    universe = DatasetUniverse(dataset)
    selected = DecisionSet(universe, (True, False, True, True)).select(True)
    live = _LiveSelectionView(universe, (selected,), resources=(universe, selected))

    after_open = dataset.length_calls
    assert live.selected_index(1) == 2
    assert dataset.length_calls == after_open

    values = live.__getitems__((1, 0, 1))
    assert [_value(sample) for sample in values] == [30, 10, 30]
    assert dataset.length_calls == after_open

    assert live.selected_index(-1) == 3
    assert dataset.length_calls == after_open


def test_large_live_opaque_scalar_lookup_is_bounded() -> None:
    count = 10_000
    universe = DatasetUniverse(
        _Dataset(
            tuple(range(count)),
            tuple(f"sample-{index}" for index in range(count)),
        )
    )
    selected = _ScanningSelection(
        universe,
        (False,) * (count - 1) + (True,),
    )
    live = _LiveSelectionView(
        universe,
        (selected,),
        resources=(universe, selected),
        poll_interval=0.0001,
    )
    initial_calls = selected.contains_calls

    with pytest.raises(IndexError):
        live.selected_index(0)

    # Opening a live reader publishes a small prefix.  A scalar lookup may
    # extend that prefix by one bounded budget, but must not wait for sealing.
    assert selected.contains_calls - initial_calls <= 4096
    assert selected.contains_calls < count

    assert selected.contains_calls == initial_calls
    live.refresh()
    assert live.selected_index(0) == count - 1
    assert selected.contains_calls == count


def test_live_selection_uses_canonical_rank_local_fixed_prefix() -> None:
    universe = DatasetUniverse(_Dataset((10, 20, 30, 40), ("a", "b", "c", "d")))
    selected = DecisionSet(universe, (True, False, True, False)).select(True)
    live = _LiveSelectionView(universe, (selected,), resources=(universe, selected))

    with shuffle_prefix(2):
        rank_groups = [
            tuple(
                tuple(group)
                for group in live._shuffle(
                    shuffle=True,
                    seed=0,
                    epoch=epoch,
                    num_replicas=2,
                    rank=rank,
                )
            )
            for epoch in (0, 1)
            for rank in range(2)
        ]

    rank_zero, rank_one, next_rank_zero, next_rank_one = rank_groups
    rank_zero_indexes = {index for group in rank_zero for index in group}
    rank_one_indexes = {index for group in rank_one for index in group}

    # Ownership is assigned from the canonical selected prefix before the
    # epoch-local shuffle.  Local order may change, but a sample never moves
    # to another rank while the live prefix remains fixed.
    assert rank_zero_indexes == {0}
    assert rank_one_indexes == {1}
    assert rank_zero_indexes.isdisjoint(rank_one_indexes)
    assert rank_zero_indexes | rank_one_indexes == {0, 1}
    assert {index for group in next_rank_zero for index in group} == rank_zero_indexes
    assert {index for group in next_rank_one for index in group} == rank_one_indexes


def test_live_single_selection_delegates_index_without_universe_scan() -> None:
    count = 4096
    dataset = _CountingDataset(
        tuple(range(count)),
        tuple(f"sample-{index}" for index in range(count)),
    )
    universe = DatasetUniverse(dataset)
    selected = _IndexedCountingSelection(
        universe,
        tuple(index % 2 == 0 for index in range(count)),
    )

    live = _LiveSelectionView(universe, (selected,), resources=(universe, selected))

    assert selected.contains_calls == 0
    assert len(live) == count // 2
    assert live.__getitems__((0, count // 2 - 1)) == [dataset[0], dataset[count - 2]]
    assert selected.contains_calls == 0
    assert selected.selected_index_calls == 2


def test_append_only_projection_reuses_incremental_selected_index_mapping() -> None:
    count = 4096
    ids = tuple(f"sample-{index}" for index in range(count))
    source = DatasetUniverse(_Dataset(tuple(range(count)), ids))
    target = DatasetUniverse(_Dataset(tuple(range(count)), ids))
    selected = _CountingSelection(
        source,
        tuple(index % 2 == 0 for index in range(count)),
    )
    projected = _AppendOnlyProjectedSelection(
        selected,
        target,
        poll_interval=0.001,
    )

    assert [projected.selected_index(index) for index in range(256)] == list(
        range(0, 512, 2)
    )
    assert selected.contains_calls <= 1024

    before = selected.contains_calls
    assert projected.selected_index(128) == 256
    assert selected.contains_calls == before
    assert projected.selected_index(-1) == 1022
    assert selected.contains_calls == before
    projected.refresh()
    assert projected.selected_index(-1) == count - 2
    assert selected.contains_calls == count


def test_rebased_live_selection_waits_on_demand_and_for_complete_operations() -> None:
    source = DatasetUniverse(_Dataset((10, 20, 30), ("a", "b", "c")))
    target = DatasetUniverse(_Dataset((300, 100, 200), ("c", "a", "b")))
    selected = _DeferredSelection(source, (False, True, True))

    rebased = SelectionView(source, (selected,)).rebase(target)

    assert rebased.universe_index(0) == 0
    assert selected.decision_waits == [2]
    assert selected.complete_waits == 0
    assert len(rebased) == 2
    assert rebased.indices == (0, 2)
    assert rebased.universe_index(-1) == 2
    assert selected.complete_waits >= 1


def test_rebased_view_closes_each_universe_and_selection_once() -> None:
    source_dataset = _ClosableDataset((10, 20), ("a", "b"))
    target_dataset = _ClosableDataset((200, 100), ("b", "a"))
    source = DatasetUniverse(source_dataset)
    target = DatasetUniverse(target_dataset)
    selected = _ClosableSelection(source, (True, False))
    rebased = SelectionView(source, (selected,)).rebase(target)

    rebased.close()
    rebased.close()

    assert source_dataset.close_calls == 1
    assert target_dataset.close_calls == 1
    assert selected.close_calls == 1


def test_rebase_rejects_non_one_to_one_lineage() -> None:
    source = DatasetUniverse(_Dataset((10, 20), ("a", "b")))
    target = DatasetUniverse(_Dataset((30, 40), ("a", "c")))
    selected = DecisionSet(source, ("ok", "bad")).select("ok")

    with pytest.raises(ValueError, match="missing sample_id 'b'"):
        selected.rebase(target)
