from __future__ import annotations

import pickle
from collections.abc import Iterator, Sequence

import pytest
from torch.utils.data import Dataset

from anydataset.dataset import (
    AnyDataset,
    DatasetUniverse,
    MapStyleABC,
    MissingSampleIdsError,
    OrderedIndexView,
    select_sample_ids,
)
from anydataset.dataset.index_view import SampleIdLookupUnavailableError
from anydataset.dataset._selection import selected_index_groups
from anydataset.types import AudioItem, AudioView, Modality, Role, Sample, Source, Spec


import numpy as np
from anydataset.dataset.metadata import Column, Field, Metadata

KEY = (Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM, "num_frames")


class _Dataset(MapStyleABC):
    def __init__(self, values: Sequence[int]) -> None:
        self.values = tuple(values)

    @property
    def metadata(self):
        return Metadata.from_columns((Field(KEY),), {KEY: Column(np.arange(len(self)))})

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> Sample:
        return {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: self.values[index]}
            )
        }

    def global_index(self, index: int) -> int:
        return 100 + index

    def sample_id(self, index: int) -> str:
        return f"sample-{index}"

    def universe_id(self) -> str:
        return "ordered-index-test-v1"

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
            raise AssertionError("view must request the complete base ordering")
        groups = ((2, 3), (0, 1), (4,)) if shuffle else ((0, 1), (2, 3), (4,))
        yield from groups


class _UnpreparedIdentityDataset(AnyDataset):
    def __init__(self) -> None:
        super().__init__(Spec(Source.HF, "example/unprepared", split="train"))
        self.prepare_calls = 0

    def prepare(self) -> list[object]:
        self.prepare_calls += 1
        self._dataset = [object()] * 3
        return self._dataset

    def sample_id(self, index: int) -> str:
        return f"sample-{index}"


class _LiveDataset(MapStyleABC):
    def __init__(
        self,
        sample_ids: Sequence[str],
        pending: Sequence[str] = (),
        *,
        sealed: bool = False,
    ) -> None:
        self.ids = list(sample_ids)
        self.pending = list(pending)
        self.sealed = sealed
        self.waits: list[tuple[int, float | None]] = []

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> Sample:
        return _Dataset(range(len(self)))[index]

    def sample_id(self, index: int) -> str:
        return self.ids[index]

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        return tuple(self.ids[index] for index in indexes)

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        self.waits.append((count, timeout))
        if len(self) >= count:
            return
        if self.pending:
            self.ids.append(self.pending.pop(0))
            return
        if self.sealed:
            raise IndexError("sealed")
        raise TimeoutError("not published")


def _values(dataset: OrderedIndexView) -> list[int]:
    values: list[int] = []
    for sample in dataset:
        audio = sample[Role.DEFAULT, Modality.AUDIO]
        assert isinstance(audio, AudioItem)
        value = audio.views[AudioView.WAVEFORM]
        assert isinstance(value, int)
        values.append(value)
    return values


def _shuffled(
    dataset: OrderedIndexView,
    *,
    rank: int,
    epoch: int = 0,
) -> tuple[int, ...]:
    return tuple(
        index
        for group in dataset._shuffle(
            shuffle=True,
            seed=0,
            epoch=epoch,
            num_replicas=2,
            rank=rank,
        )
        for index in group
    )


def test_preserves_explicit_order_and_delegates_rows() -> None:
    selected = OrderedIndexView(_Dataset(range(5)), (3, 0, 2))

    assert _values(selected) == [3, 0, 2]
    assert selected.indices == (3, 0, 2)
    assert selected.metadata[1][KEY] == 0
    assert selected.global_index(2) == 102
    assert selected.sample_id(1) == "sample-0"
    assert selected.universe_id() == "ordered-index-test-v1"


@pytest.mark.parametrize("indices", [(1, 1), (-1,), (3,), (True,)])
def test_rejects_duplicate_or_out_of_range_indices(
    indices: tuple[object, ...],
) -> None:
    with pytest.raises((TypeError, ValueError, IndexError)):
        OrderedIndexView(_Dataset(range(3)), indices)  # type: ignore[arg-type]


def test_preserves_base_groups_and_distributes_positions() -> None:
    selected = OrderedIndexView(_Dataset(range(5)), (3, 0, 4, 2))

    first = _shuffled(selected, rank=0)
    second = _shuffled(selected, rank=1)

    # Ownership is assigned from the view's canonical logical positions
    # before epoch-local shuffling.  The order within each rank is therefore
    # intentionally not part of the cross-rank contract.
    assert set(first) == {0, 1}
    assert set(second) == {2, 3}
    assert set(first).isdisjoint(second)
    assert set(first) | set(second) == set(range(len(selected)))

    # Changing the epoch may change local order, but never moves a logical
    # position to another rank (the invariant required by rank-local costs).
    next_first = _shuffled(selected, rank=0, epoch=1)
    next_second = _shuffled(selected, rank=1, epoch=1)
    assert set(next_first) == set(first)
    assert set(next_second) == set(second)


def test_selected_group_intersection_is_bounded_before_first_yield() -> None:
    class _LazyGroup(Sequence[int]):
        def __init__(self, length: int) -> None:
            self.length = length
            self.reads = 0

        def __len__(self) -> int:
            return self.length

        def __getitem__(self, index: int) -> int:
            self.reads += 1
            if index < 0 or index >= self.length:
                raise IndexError(index)
            return index

    group = _LazyGroup(1_000_000)

    class _LazyGroupedDataset(_Dataset):
        def __init__(self) -> None:
            super().__init__((0,))

        def __len__(self) -> int:
            return group.length

        def _shuffle(
            self,
            *,
            shuffle: bool,
            seed: int,
            epoch: int,
            num_replicas: int,
            rank: int,
        ) -> Iterator[Sequence[int]]:
            del shuffle, seed, epoch, num_replicas, rank
            yield group

    selected = OrderedIndexView(_LazyGroupedDataset(), (0,))

    assert tuple(
        next(
            selected._shuffle(
                shuffle=False,
                seed=0,
                epoch=0,
                num_replicas=1,
                rank=0,
            )
        )
    ) == (0,)
    assert group.reads <= 4096


def test_sorted_selected_group_mapping_does_not_materialize_positions() -> None:
    accesses = 0

    class _LazySortedIndexes(Sequence[int]):
        def __len__(self) -> int:
            return 1_000_000

        def __getitem__(self, index: int) -> int:
            nonlocal accesses
            if index < 0 or index >= len(self):
                raise IndexError(index)
            accesses += 1
            return index * 2

        def __iter__(self):
            raise AssertionError("sorted lookup must not enumerate the index list")

    iterator = selected_index_groups(
        _Dataset((0,)),
        _LazySortedIndexes(),
        shuffle=False,
        seed=0,
        epoch=0,
        num_replicas=1,
        rank=0,
        indices_sorted=True,
    )

    assert tuple(next(iterator)) == (0,)
    assert accesses < 64


def test_supports_plain_map_style_dataset() -> None:
    class _PlainDataset(Dataset[Sample]):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int) -> Sample:
            return _Dataset(range(4))[index]

    selected = OrderedIndexView(_PlainDataset(), (3, 1, 2))

    assert _values(selected) == [3, 1, 2]
    assert tuple(
        index
        for group in selected._shuffle(
            shuffle=False,
            seed=0,
            epoch=0,
            num_replicas=2,
            rank=0,
        )
        for index in group
    ) == (0, 1)


def test_pickle_round_trip() -> None:
    selected = OrderedIndexView(_Dataset(range(5)), (4, 1))

    restored = pickle.loads(pickle.dumps(selected))

    assert restored.indices == (4, 1)
    assert _values(restored) == [4, 1]


def test_context_manager_forwards_lifecycle_once() -> None:
    class _OwnedDataset(_Dataset):
        def __init__(self) -> None:
            super().__init__(range(3))
            self.enter_calls = 0
            self.close_calls = 0

        def __enter__(self) -> _OwnedDataset:
            self.enter_calls += 1
            return self

        def close(self) -> None:
            self.close_calls += 1

    owner = _OwnedDataset()
    selected = OrderedIndexView(owner, (2, 0))

    with selected as opened:
        assert opened is selected
        assert _values(opened) == [2, 0]

    selected.close()
    assert owner.enter_calls == 1
    assert owner.close_calls == 1
    with pytest.raises(RuntimeError, match="closed"):
        len(selected)
    with pytest.raises(RuntimeError, match="closed"):
        selected[0]


def test_select_sample_ids_preserves_request_order_and_uses_batch_identity() -> None:
    class _BatchIdentityDataset(_Dataset):
        def __init__(self) -> None:
            super().__init__(range(5))
            self.requests: list[tuple[int, ...]] = []

        def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
            positions = tuple(indexes)
            self.requests.append(positions)
            return tuple(self.sample_id(index) for index in positions)

    source = _BatchIdentityDataset()

    selected = select_sample_ids(source, ("sample-4", "sample-1"))

    assert selected.indices == (4, 1)
    assert _values(selected) == [4, 1]
    assert source.requests == [(0, 1, 2, 3, 4)]


def test_select_sample_ids_prefers_explicit_index_without_forward_scan() -> None:
    class _IndexedDataset(_Dataset):
        def __init__(self) -> None:
            super().__init__(range(100_000))
            self.lookup_requests: list[tuple[str, ...]] = []
            self.forward_calls = 0

        def sample_id(self, index: int) -> str:
            self.forward_calls += 1
            return super().sample_id(index)

        def lookup_sample_ids(
            self,
            sample_ids: Sequence[str],
        ) -> dict[str, int]:
            request = tuple(sample_ids)
            self.lookup_requests.append(request)
            return {
                sample_id: int(sample_id.removeprefix("sample-"))
                for sample_id in request
                if sample_id in {"sample-99999", "sample-2"}
            }

    source = _IndexedDataset()

    selected = select_sample_ids(source, ("sample-99999", "sample-2"))

    assert selected.indices == (99_999, 2)
    assert source.lookup_requests == [("sample-99999", "sample-2")]
    assert source.forward_calls == 0


def test_select_sample_ids_uses_index_through_dataset_universe() -> None:
    class _IndexedDataset(_Dataset):
        def __init__(self) -> None:
            super().__init__(range(100_000))
            self.forward_calls = 0

        def sample_id(self, index: int) -> str:
            self.forward_calls += 1
            return super().sample_id(index)

        sample_id_index = {"sample-90000": 90_000}

    source = _IndexedDataset()
    selected = select_sample_ids(
        DatasetUniverse(source),
        ("sample-90000",),
    )

    assert selected.indices == (90_000,)
    assert source.forward_calls == 0


def test_select_sample_ids_bounds_forward_fallback_for_large_dataset() -> None:
    class _ObservedDataset(_Dataset):
        def __init__(self) -> None:
            super().__init__(range(100_000))
            self.forward_calls = 0

        def sample_id(self, index: int) -> str:
            self.forward_calls += 1
            return super().sample_id(index)

    source = _ObservedDataset()

    with pytest.raises(SampleIdLookupUnavailableError):
        select_sample_ids(source, ("sample-99999",))

    assert source.forward_calls <= 4096


def test_select_sample_ids_requires_explicit_opt_in_for_full_fallback_scan() -> None:
    source = _Dataset(range(100_000))

    selected = select_sample_ids(
        source,
        ("sample-99999",),
        allow_scan=True,
    )

    assert selected.indices == (99_999,)


def test_select_sample_ids_rejects_unprepared_physical_dataset() -> None:
    source = _UnpreparedIdentityDataset()

    with pytest.raises(RuntimeError, match=r"prepare\(\) first"):
        select_sample_ids(source, ("sample-1",))

    assert source.prepare_calls == 0


def test_empty_sample_id_selection_does_not_prepare_physical_dataset() -> None:
    source = _UnpreparedIdentityDataset()

    selected = select_sample_ids(source, ())

    assert selected.indices == ()
    assert source.prepare_calls == 0


def test_empty_sample_id_batch_does_not_prepare_physical_dataset() -> None:
    source = _UnpreparedIdentityDataset()

    assert source.sample_ids(()) == ()
    assert source.prepare_calls == 0


def test_select_sample_ids_rejects_duplicate_requests_before_scanning() -> None:
    class _ObservedDataset(_Dataset):
        calls = 0

        def sample_id(self, index: int) -> str:
            self.calls += 1
            return super().sample_id(index)

    source = _ObservedDataset(range(3))

    with pytest.raises(ValueError, match="sample_ids must be unique"):
        select_sample_ids(source, ("sample-1", "sample-2", "sample-1"))

    assert source.calls == 0


def test_select_sample_ids_reports_every_missing_id_in_request_order() -> None:
    with pytest.raises(MissingSampleIdsError) as raised:
        select_sample_ids(
            _Dataset(range(3)),
            ("missing-z", "sample-1", "missing-a"),
        )

    assert raised.value.sample_ids == ("missing-z", "missing-a")
    assert not hasattr(raised.value, "missing_sample_ids")


def test_select_sample_ids_accepts_an_empty_request_without_scanning() -> None:
    class _ObservedDataset(_Dataset):
        calls = 0

        def sample_id(self, index: int) -> str:
            self.calls += 1
            return super().sample_id(index)

    source = _ObservedDataset(range(3))

    selected = select_sample_ids(source, ())

    assert selected.indices == ()
    assert len(selected) == 0
    assert source.calls == 0


def test_select_sample_ids_rejects_duplicate_source_lineage() -> None:
    class _DuplicateIdentityDataset(_Dataset):
        def sample_id(self, index: int) -> str:
            return "same" if index < 2 else f"sample-{index}"

    with pytest.raises(ValueError, match="dataset contains duplicate sample_id"):
        select_sample_ids(_DuplicateIdentityDataset(range(3)), ("sample-2",))


def test_select_sample_ids_follows_new_ids_and_preserves_request_order() -> None:
    source = _LiveDataset(("sample-0",), ("sample-5", "sample-1"))

    selected = select_sample_ids(
        source,
        ("sample-1", "sample-5"),
        follow=True,
        poll_interval=0.01,
    )

    assert selected.indices == (2, 1)
    assert selected.sample_ids((0, 1)) == ("sample-1", "sample-5")
    assert [count for count, _timeout in source.waits] == [2, 3]


def test_select_sample_ids_reports_missing_ids_after_live_source_seals() -> None:
    source = _LiveDataset(("sample-0",), sealed=True)

    with pytest.raises(MissingSampleIdsError) as raised:
        select_sample_ids(
            source,
            ("missing-z", "sample-0", "missing-a"),
            follow=True,
        )

    assert raised.value.sample_ids == ("missing-z", "missing-a")


def test_select_sample_ids_timeout_names_every_still_missing_id() -> None:
    source = _LiveDataset(("sample-0",))

    with pytest.raises(TimeoutError) as raised:
        select_sample_ids(
            source,
            ("missing-z", "sample-0", "missing-a"),
            follow=True,
            timeout=0,
        )

    assert "'missing-z', 'missing-a'" in str(raised.value)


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
def test_select_sample_ids_rejects_invalid_follow_options(
    timeout: float | None,
    poll_interval: float,
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        select_sample_ids(
            _LiveDataset(("sample-0",)),
            ("missing",),
            follow=True,
            timeout=timeout,
            poll_interval=poll_interval,
        )


def test_select_sample_ids_follow_requires_live_reader_contract() -> None:
    with pytest.raises(TypeError, match="live dataset with sealed and wait_until"):
        select_sample_ids(_Dataset(range(3)), ("sample-1",), follow=True)
