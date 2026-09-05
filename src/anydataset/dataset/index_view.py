from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence, Sized
from contextlib import nullcontext
from typing import Any, Callable, cast

from torch.utils.data import Dataset

from .._validation import optional_non_negative_float, positive_float
from ..types.item import Sample
from ._identity import SampleIdentity, resolve_sample_ids
from ._selection import selected_index_groups
from ._shuffle import active_shuffle_prefix, planned_shuffle_length, shuffle_prefix
from .abc import AnyDataset, MapStyleABC
from ._guards import require_prepared, unprepared_anydataset


# A forward ``sample_id`` implementation cannot answer an arbitrary ID query
# without walking the dataset.  Keep the compatibility fallback deliberately
# bounded; persistent readers should expose one of the lookup contracts below.
_MAX_UNINDEXED_SAMPLE_ID_SCAN = 4096
_SAMPLE_ID_LOOKUP_METHODS = (
    "lookup_sample_ids",
    "sample_id_lookup",
    "sample_id_positions",
    "lookup_sample_id_positions",
    "positions_for_sample_ids",
)
_SAMPLE_ID_SINGLE_LOOKUP_METHODS = (
    "lookup_sample_id",
    "position_for_sample_id",
    "sample_id_to_position",
)
_SAMPLE_ID_LOOKUP_ATTRIBUTES = (
    "sample_id_index",
    "sample_id_to_index",
    "_sample_id_index",
    "_sample_id_to_index",
)


class OrderedIndexView(MapStyleABC):
    """Read unique dataset positions in an explicit caller-defined order."""

    __slots__ = ("_allow_scan", "_closed", "_dataset", "_indices")

    def __init__(
        self,
        dataset: Dataset[Sample],
        indices: Sequence[int],
        *,
        allow_scan: bool = False,
    ) -> None:
        if not isinstance(dataset, Dataset) or not isinstance(dataset, Sized):
            raise TypeError("dataset must be a map-style torch Dataset.")
        if isinstance(indices, (str, bytes, bytearray)) or not isinstance(
            indices,
            Sequence,
        ):
            raise TypeError("indices must be a sequence of integers.")
        if type(allow_scan) is not bool:
            raise TypeError("allow_scan must be a boolean.")
        self._dataset = dataset
        self._allow_scan = allow_scan
        # An empty projection is valid for every sized dataset. Avoid probing
        # ``len(dataset)`` so an unprepared physical source stays lazy.
        if indices:
            require_prepared(
                dataset,
                "OrderedIndexView",
                allow_scan=allow_scan,
            )
        self._indices = () if not indices else _indices(indices, len(dataset))
        self._closed = False

    @property
    def dataset(self) -> Dataset[Sample]:
        self._ensure_open()
        return self._dataset

    @property
    def indices(self) -> tuple[int, ...]:
        return self._indices

    def __len__(self) -> int:
        self._ensure_open()
        return len(self._indices)

    def __getitem__(self, index: int) -> Sample:
        self._require_ready()
        return self.dataset[self._indices[index]]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        self._require_ready()
        positions = tuple(self._indices[index] for index in indexes)
        getitems = getattr(self.dataset, "__getitems__", None)
        if callable(getitems):
            values = getitems(positions)
            if not isinstance(values, Sequence):
                raise TypeError("dataset batch read must return a sequence.")
            samples = list(cast(Sequence[Sample], values))
        else:
            samples = [self.dataset[position] for position in positions]
        if len(samples) != len(positions):
            raise ValueError("dataset batch read returned the wrong sample count.")
        return samples

    def cost_row(self, index: int) -> Any:
        self._require_ready()
        position = self._indices[index]
        method = getattr(self.dataset, "cost_row", None)
        if not callable(method):
            raise NotImplementedError(
                f"{type(self).__qualname__} cannot provide cost_row() because "
                f"wrapped dataset {type(self.dataset).__qualname__} has no "
                "explicit cost_row capability"
            )
        return cast(Callable[[int], Any], method)(position)

    def global_index(self, index: int) -> int:
        self._require_ready()
        position = self._indices[index]
        method = getattr(self.dataset, "global_index", None)
        if not callable(method):
            return position
        return cast(Callable[[int], int], method)(position)

    def sample_id(self, index: int) -> str:
        self._require_ready()
        position = self._indices[index]
        method = getattr(self.dataset, "sample_id", None)
        if not callable(method):
            raise TypeError("OrderedIndexView dataset does not provide sample_id().")
        value = cast(Callable[[int], str], method)(position)
        if not isinstance(value, str) or not value:
            raise ValueError("sample_id() must return a non-empty string.")
        return value

    def sample_ids(self, indexes: Sequence[int]) -> tuple[str, ...]:
        self._require_ready()
        positions = tuple(self._indices[index] for index in indexes)
        if not isinstance(self.dataset, SampleIdentity):
            raise TypeError("OrderedIndexView dataset does not provide sample_id().")
        return resolve_sample_ids(self.dataset, positions)

    def lookup_sample_ids(self, sample_ids: Sequence[str]) -> Mapping[str, int] | None:
        """Project an underlying bounded ID index into view positions."""

        self._require_ready()
        lookup = _sample_id_lookup(self.dataset)
        if lookup is None:
            return None
        base_positions: dict[str, int] = {}
        _merge_lookup_positions(
            self.dataset,
            sample_ids,
            base_positions,
            lookup(sample_ids),
        )
        view_positions = {base: view for view, base in enumerate(self._indices)}
        return {
            sample_id: view_positions[base]
            for sample_id, base in base_positions.items()
            if base in view_positions
        }

    def universe_id(self) -> str | None:
        self._require_ready()
        method = getattr(self.dataset, "universe_id", None)
        if not callable(method):
            return None
        value = cast(Callable[[], str | None], method)()
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError("universe_id() must return a non-empty string or None.")
        return value

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._dataset, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> OrderedIndexView:
        self._ensure_open()
        self._require_ready()
        enter = getattr(self._dataset, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("OrderedIndexView is closed.")

    def _require_ready(self) -> None:
        require_prepared(
            self._dataset,
            "OrderedIndexView",
            # Pickles written before ``allow_scan`` was added do not carry the
            # slot.  Missing state is deliberately conservative.
            allow_scan=getattr(self, "_allow_scan", False),
        )

    def __setstate__(self, state: object) -> None:
        """Restore slot state while migrating pickles without ``_allow_scan``."""

        if isinstance(state, tuple) and len(state) == 2:
            namespace, values = state
            if namespace is not None or not isinstance(values, dict):
                raise TypeError("Invalid OrderedIndexView pickle state.")
        elif isinstance(state, dict):
            values = state
        else:
            raise TypeError("Invalid OrderedIndexView pickle state.")
        required = {"_closed", "_dataset", "_indices"}
        if not required.issubset(values):
            raise TypeError("Invalid OrderedIndexView pickle state.")
        self._closed = values["_closed"]
        self._dataset = values["_dataset"]
        self._indices = values["_indices"]
        self._allow_scan = values.get("_allow_scan", False)
        if type(self._closed) is not bool or type(self._allow_scan) is not bool:
            raise TypeError("Invalid OrderedIndexView pickle lifecycle state.")
        if not isinstance(self._indices, tuple):
            raise TypeError("Invalid OrderedIndexView pickle indices state.")

    def _shuffle(
        self,
        *,
        shuffle: bool,
        seed: int,
        epoch: int,
        num_replicas: int,
        rank: int,
    ) -> Iterator[Sequence[int]]:
        self._require_ready()
        prefix = active_shuffle_prefix()
        indices = self._indices
        source_prefix: int | None = None
        if prefix is not None:
            logical_count = planned_shuffle_length(len(self))
            indices = self._indices[:logical_count]
            source_prefix = 0 if not indices else max(indices) + 1
        if not isinstance(self.dataset, MapStyleABC):
            yield from super()._shuffle(
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )
            return
        context = nullcontext() if prefix is None else shuffle_prefix(source_prefix)
        with context:
            yield from selected_index_groups(
                self.dataset,
                indices,
                shuffle=shuffle,
                seed=seed,
                epoch=epoch,
                num_replicas=num_replicas,
                rank=rank,
            )


class MissingSampleIdsError(LookupError):
    """Raised when one or more requested lineage IDs are absent from a dataset.

    ``sample_ids`` keeps the missing IDs in the caller's original order.  A
    single exception therefore describes the complete lookup result instead of
    forcing callers to discover missing IDs one at a time.
    """

    def __init__(self, sample_ids: Sequence[str]) -> None:
        self.sample_ids = tuple(sample_ids)
        rendered = ", ".join(repr(sample_id) for sample_id in self.sample_ids)
        super().__init__(f"dataset is missing requested sample_id(s): {rendered}.")


class SampleIdLookupUnavailableError(LookupError):
    """Raised when an unindexed dataset cannot answer an ID query safely.

    A forward-only ``sample_id(index)`` contract has no bounded way to find an
    arbitrary ID.  Callers can either provide a persistent lookup on the
    dataset or explicitly opt into the legacy full scan with ``allow_scan``.
    """

    def __init__(self, sample_count: int, max_scan: int) -> None:
        self.sample_count = sample_count
        self.max_scan = max_scan
        super().__init__(
            "sample_id lookup requires an indexed dataset for "
            f"{sample_count} samples; scanned at most {max_scan}. "
            "Expose lookup_sample_ids()/sample_id_positions() or pass "
            "allow_scan=True for an explicit full scan."
        )


def select_sample_ids(
    dataset: Dataset[Sample],
    sample_ids: Sequence[str],
    *,
    follow: bool = False,
    timeout: float | None = None,
    poll_interval: float = 0.1,
    allow_scan: bool = False,
) -> OrderedIndexView:
    """Return a view for unique lineage IDs in the requested order.

    Indexed readers should expose ``lookup_sample_ids(ids)`` (or the equivalent
    ``sample_id_positions(ids)``) and return a mapping from IDs to dense
    positions.  The lookup is used before any forward identity reads.  For
    legacy forward-only datasets, at most a small prefix is scanned by default;
    callers must pass ``allow_scan=True`` to authorize a full fallback scan.
    The caller's order is preserved, duplicate requests are rejected, and all
    missing IDs are reported together through :class:`MissingSampleIdsError`.

    With ``follow=True``, the dataset must expose the public append-only live
    reader contract: ``sealed`` and ``wait_until(count, timeout=...)``.  The
    lookup is repeated after each newly published suffix.  Forward-only
    fallbacks scan only bounded suffixes unless ``allow_scan=True``.  Missing
    IDs remain pending while the dataset can grow, become
    :class:`MissingSampleIdsError` once it is sealed, and are included in the
    message of a timeout.
    """

    _validate_sample_id_dataset(dataset)
    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    requested = _requested_sample_ids(sample_ids)
    timeout, poll_interval = _validate_follow_options(
        follow,
        timeout,
        poll_interval,
    )
    if not requested:
        return OrderedIndexView(dataset, (), allow_scan=allow_scan)
    if not allow_scan:
        unprepared = _unprepared_anydataset(dataset)
        if unprepared is not None:
            raise RuntimeError(
                "select_sample_ids() requires a prepared AnyDataset by default; "
                "call prepare() first or pass allow_scan=True for an explicit "
                "source preparation."
            )
    positions: dict[str, int] = {}
    scanned = 0
    lookup = _sample_id_lookup(dataset)
    if lookup is not None:
        lookup_result = lookup(requested)
        if lookup_result is None:
            # DatasetUniverse and similar transparent wrappers return None when
            # their underlying dataset has no bounded index of its own.
            lookup = None
        else:
            _merge_lookup_positions(dataset, requested, positions, lookup_result)
            scanned = len(cast(Sized, dataset))
    if lookup is None and not positions:
        sample_count = len(cast(Sized, dataset))
        if (
            not allow_scan
            and sample_count > _MAX_UNINDEXED_SAMPLE_ID_SCAN
            and not follow
        ):
            # A bounded prefix can still satisfy IDs near the head without
            # turning an arbitrary query into an unbounded operation.
            scanned = _extend_sample_id_positions(
                dataset,
                positions,
                start=0,
                stop=min(sample_count, _MAX_UNINDEXED_SAMPLE_ID_SCAN),
                requested=requested,
                stop_when_found=True,
            )
            if _missing_sample_ids(requested, positions):
                raise SampleIdLookupUnavailableError(
                    sample_count,
                    _MAX_UNINDEXED_SAMPLE_ID_SCAN,
                )
        else:
            scanned = _extend_sample_id_positions(
                dataset,
                positions,
                start=0,
                stop=(
                    None
                    if allow_scan or not follow
                    else min(sample_count, _MAX_UNINDEXED_SAMPLE_ID_SCAN)
                ),
                requested=requested,
                stop_when_found=not allow_scan,
            )
    if follow:
        scanned = _follow_sample_ids(
            dataset,
            requested,
            positions,
            scanned=scanned,
            timeout=timeout,
            poll_interval=poll_interval,
            lookup=lookup,
            allow_scan=allow_scan,
        )
    missing = _missing_sample_ids(requested, positions)
    if missing:
        raise MissingSampleIdsError(missing)
    return OrderedIndexView(
        dataset,
        tuple(positions[sample_id] for sample_id in requested),
        allow_scan=allow_scan,
    )


def _validate_sample_id_dataset(dataset: object) -> None:
    if not isinstance(dataset, Dataset) or not isinstance(dataset, Sized):
        raise TypeError("dataset must be a sized map-style torch Dataset.")
    if not isinstance(dataset, SampleIdentity):
        raise TypeError("dataset must provide sample_id().")


def _unprepared_anydataset(value: object) -> AnyDataset | None:
    """Find an unprepared physical dataset without touching its ``dataset`` property."""

    return unprepared_anydataset(value)


def _requested_sample_ids(sample_ids: Sequence[str]) -> tuple[str, ...]:
    if isinstance(sample_ids, (str, bytes, bytearray)) or not isinstance(
        sample_ids, Sequence
    ):
        raise TypeError("sample_ids must be a sequence of non-empty strings.")
    requested: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    for position, sample_id in enumerate(sample_ids):
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"sample_ids[{position}] must be a non-empty string.")
        if sample_id in seen:
            if sample_id not in duplicates:
                duplicates.append(sample_id)
        else:
            seen.add(sample_id)
            requested.append(sample_id)
    if duplicates:
        rendered = ", ".join(repr(sample_id) for sample_id in duplicates)
        raise ValueError(f"sample_ids must be unique; repeated ID(s): {rendered}.")
    return tuple(requested)


def _extend_sample_id_positions(
    dataset: Dataset[Sample],
    positions: dict[str, int],
    *,
    start: int,
    stop: int | None = None,
    requested: Sequence[str] | None = None,
    stop_when_found: bool = False,
) -> int:
    identity = cast(SampleIdentity, dataset)
    length = len(cast(Sized, dataset))
    if length < start:
        raise RuntimeError(
            "live dataset length decreased while resolving sample_id values."
        )
    end = length if stop is None else min(stop, length)
    if end < start:
        return start
    requested_set = None if requested is None else frozenset(requested)
    duplicates: dict[str, list[int]] = {}
    # Resolve bounded batches so a request satisfied near the head does not
    # force ``sample_ids`` to materialize the remainder of a large dataset.
    batch_size = 1024
    scanned = start
    while scanned < end:
        batch_stop = min(scanned + batch_size, end)
        resolved = resolve_sample_ids(identity, range(scanned, batch_stop))
        for position, sample_id in enumerate(resolved, start=scanned):
            previous = positions.get(sample_id)
            if previous is not None:
                duplicates.setdefault(sample_id, [previous]).append(position)
                continue
            positions[sample_id] = position
        scanned = batch_stop
        if (
            stop_when_found
            and requested_set is not None
            and requested_set.issubset(positions)
        ):
            break
    if duplicates:
        rendered = ", ".join(
            f"{sample_id!r} at positions {tuple(positions_list)!r}"
            for sample_id, positions_list in duplicates.items()
        )
        raise ValueError(f"dataset contains duplicate sample_id(s): {rendered}.")
    return scanned


def _follow_sample_ids(
    dataset: Dataset[Sample],
    requested: tuple[str, ...],
    positions: dict[str, int],
    *,
    scanned: int,
    timeout: float | None,
    poll_interval: float,
    lookup: Callable[[Sequence[str]], object] | None,
    allow_scan: bool,
) -> int:
    wait_until = getattr(dataset, "wait_until", None)
    if not callable(wait_until) or not hasattr(dataset, "sealed"):
        raise TypeError(
            "follow=True requires a live dataset with sealed and "
            "wait_until(count, timeout=...)."
        )
    wait = cast(Callable[..., None], wait_until)
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
        missing = _missing_sample_ids(requested, positions)
        if not missing:
            return scanned
        if _dataset_sealed(dataset):
            raise MissingSampleIdsError(missing)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _sample_id_timeout(missing, timeout)
            wait_timeout = min(poll_interval, remaining)
        else:
            wait_timeout = poll_interval
        try:
            wait(scanned + 1, timeout=wait_timeout)
        except TimeoutError:
            if deadline is not None and time.monotonic() >= deadline:
                if lookup is not None:
                    _merge_lookup_positions(
                        dataset,
                        requested,
                        positions,
                        lookup(requested),
                    )
                    scanned = len(cast(Sized, dataset))
                else:
                    sample_count = len(cast(Sized, dataset))
                    scanned = _extend_sample_id_positions(
                        dataset,
                        positions,
                        start=scanned,
                        requested=requested,
                        stop=(
                            None
                            if allow_scan
                            else min(
                                sample_count,
                                scanned + _MAX_UNINDEXED_SAMPLE_ID_SCAN,
                            )
                        ),
                        stop_when_found=not allow_scan,
                    )
                missing = _missing_sample_ids(requested, positions)
                if not missing:
                    return scanned
                if _dataset_sealed(dataset):
                    raise MissingSampleIdsError(missing) from None
                raise _sample_id_timeout(missing, timeout) from None
        except IndexError:
            if not _dataset_sealed(dataset):
                raise
        if lookup is not None:
            _merge_lookup_positions(
                dataset,
                requested,
                positions,
                lookup(requested),
            )
            scanned = len(cast(Sized, dataset))
        else:
            sample_count = len(cast(Sized, dataset))
            scanned = _extend_sample_id_positions(
                dataset,
                positions,
                start=scanned,
                requested=requested,
                stop=(
                    None
                    if allow_scan
                    else min(
                        sample_count,
                        scanned + _MAX_UNINDEXED_SAMPLE_ID_SCAN,
                    )
                ),
                stop_when_found=not allow_scan,
            )


def _sample_id_lookup(
    dataset: object,
) -> Callable[[Sequence[str]], object] | None:
    """Find an explicit, bounded sample-ID lookup without invoking a scan."""

    for name in _SAMPLE_ID_LOOKUP_METHODS:
        method = getattr(dataset, name, None)
        if callable(method):
            return cast(Callable[[Sequence[str]], object], method)
    for name in _SAMPLE_ID_SINGLE_LOOKUP_METHODS:
        method = getattr(dataset, name, None)
        if callable(method):

            def single_lookup(
                requested: Sequence[str],
                lookup: Callable[[str], object] = method,
            ) -> Mapping[str, object]:
                values: dict[str, object] = {}
                for sample_id in requested:
                    try:
                        values[sample_id] = lookup(sample_id)
                    except KeyError:
                        continue
                return values

            return single_lookup
    for name in _SAMPLE_ID_LOOKUP_ATTRIBUTES:
        value = getattr(dataset, name, None)
        if isinstance(value, Mapping):
            return lambda requested, index=value: {
                sample_id: index[sample_id]
                for sample_id in requested
                if sample_id in index
            }
        if callable(value):
            return lambda requested, index=value: index()
    return None


def _merge_lookup_positions(
    dataset: Dataset[Sample],
    requested: Sequence[str],
    positions: dict[str, int],
    result: object,
) -> None:
    """Validate and merge one bounded lookup response."""

    if result is None:
        return
    values: Mapping[object, object] | None = None
    if isinstance(result, Mapping):
        values = result
    elif isinstance(result, Sequence) and not isinstance(
        result,
        (str, bytes, bytearray),
    ):
        raw = tuple(result)
        if all(
            isinstance(pair, Sequence)
            and not isinstance(pair, (str, bytes, bytearray))
            and len(pair) == 2
            for pair in raw
        ):
            values = dict(cast(Sequence[tuple[object, object]], raw))
        elif len(raw) == len(requested):
            values = dict(zip(requested, raw, strict=True))
    if values is None:
        raise TypeError(
            "sample ID lookup must return a mapping or one position per request."
        )
    length = len(cast(Sized, dataset))
    for sample_id in requested:
        if sample_id not in values:
            continue
        value = values[sample_id]
        if value is None:
            continue
        if type(value) is not int:
            raise TypeError("sample ID lookup positions must be integers or None.")
        if value < 0 or value >= length:
            raise IndexError(
                f"sample ID lookup position {value} is outside dataset length {length}."
            )
        previous = positions.get(sample_id)
        if previous is not None and previous != value:
            raise ValueError(
                f"sample ID lookup returned conflicting positions for {sample_id!r}."
            )
        positions[sample_id] = value


def _dataset_sealed(dataset: object) -> bool:
    sealed = getattr(dataset, "sealed", None)
    if type(sealed) is not bool:
        raise TypeError("live dataset sealed must be a boolean.")
    return sealed


def _missing_sample_ids(
    requested: Sequence[str],
    positions: dict[str, int],
) -> tuple[str, ...]:
    return tuple(sample_id for sample_id in requested if sample_id not in positions)


def _sample_id_timeout(
    missing: Sequence[str],
    timeout: float | None,
) -> TimeoutError:
    rendered = ", ".join(repr(sample_id) for sample_id in missing)
    return TimeoutError(
        f"sample_id lookup timed out after {timeout} seconds; still missing: "
        f"{rendered}."
    )


def _validate_follow_options(
    follow: bool,
    timeout: float | None,
    poll_interval: float,
) -> tuple[float | None, float]:
    if type(follow) is not bool:
        raise TypeError("follow must be a boolean.")
    normalized_timeout = optional_non_negative_float("timeout", timeout)
    normalized_poll_interval = positive_float("poll_interval", poll_interval)
    return normalized_timeout, normalized_poll_interval


def _indices(values: Sequence[int], length: int) -> tuple[int, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise TypeError("indices must be a sequence of integers.")
    output: list[int] = []
    seen: set[int] = set()
    for position, value in enumerate(values):
        if type(value) is not int:
            raise TypeError(f"indices[{position}] must be an integer.")
        if value < 0:
            raise ValueError(f"indices[{position}] must be non-negative.")
        if value >= length:
            raise IndexError(
                f"indices[{position}] exceeds dataset length {length}: {value}."
            )
        if value in seen:
            raise ValueError(
                f"indices must be unique; dataset index {value} is repeated."
            )
        output.append(value)
        seen.add(value)
    return tuple(output)


__all__ = [
    "MissingSampleIdsError",
    "OrderedIndexView",
    "SampleIdLookupUnavailableError",
    "select_sample_ids",
]
