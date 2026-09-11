from __future__ import annotations

from pathlib import Path

import pytest

import anydataset.filter._catalog as catalog_module
import anydataset.filter._selection as selection_module


def _entry(
    revision: int,
    start: int,
    sample_count: int = 1,
    *,
    segment_id: str | None = None,
) -> catalog_module._DecisionCatalogEntry:
    return catalog_module._DecisionCatalogEntry(
        revision=revision,
        segment_id=segment_id or f"segment-{revision}",
        start=start,
        sample_count=sample_count,
        identity_key="0" * 16,
        rule_key="1" * 16,
        generation=f"{revision:032x}",
        counts=(("accept", sample_count),),
    )


class _NoSliceEntries(tuple[catalog_module._DecisionCatalogEntry, ...]):
    """Sequence that exposes accidental historical-prefix slicing in tests."""

    def __getitem__(self, index: int | slice):  # type: ignore[override]
        if isinstance(index, slice):
            raise AssertionError("incremental catalog code sliced its history")
        return super().__getitem__(index)


def test_lineage_sync_reads_only_new_suffix_without_copying_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = Path("/synthetic/catalog.json")
    previous = (_entry(0, 0), _entry(1, 1))
    index = catalog_module._DecisionLineageIndex(
        path=path,
        entries=previous,
        sample_ids={"sample-0", "sample-1"},
    )
    current = _NoSliceEntries((*previous, _entry(2, 2)))
    catalog = catalog_module._DecisionCatalog(path, {}, current)
    reads: list[int] = []

    def read_lineage(
        _catalog: object,
        entry: catalog_module._DecisionCatalogEntry,
        **_kwargs: object,
    ) -> tuple[str, ...]:
        reads.append(entry.revision)
        return (f"sample-{entry.start}",)

    monkeypatch.setattr(catalog_module, "_read_decision_lineage", read_lineage)

    synced = index.sync(catalog)

    assert synced.previous_count == 2
    assert synced.lineages == (("sample-2",),)
    assert reads == [2]
    assert index.sample_ids == {"sample-0", "sample-1", "sample-2"}


def test_lineage_sync_rejects_boundary_replacement_without_history_scan() -> None:
    path = Path("/synthetic/catalog.json")
    previous = (_entry(0, 0), _entry(1, 1))
    index = catalog_module._DecisionLineageIndex(
        path=path,
        entries=previous,
        sample_ids={"sample-0", "sample-1"},
    )
    replacement = _NoSliceEntries((_entry(0, 0, segment_id="changed"), _entry(1, 1)))

    with pytest.raises(ValueError, match="catalog prefix changed"):
        index.sync(catalog_module._DecisionCatalog(path, {}, replacement))


def test_lineage_sync_explicit_scan_detects_interior_replacement() -> None:
    path = Path("/synthetic/catalog.json")
    previous = (_entry(0, 0), _entry(1, 1), _entry(2, 2))
    index = catalog_module._DecisionLineageIndex(
        path=path,
        entries=previous,
        sample_ids={"sample-0", "sample-1", "sample-2"},
    )
    replacement = (*previous[:1], _entry(1, 1, segment_id="changed"), previous[2])

    with pytest.raises(ValueError, match="catalog prefix changed"):
        index.sync(
            catalog_module._DecisionCatalog(path, {}, replacement),
            allow_scan=True,
        )


def test_lineage_sync_rejects_oversized_increment_before_sidecar_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = Path("/synthetic/catalog.json")
    previous = (_entry(0, 0),)
    index = catalog_module._DecisionLineageIndex(
        path=path,
        entries=previous,
        sample_ids={"sample-0"},
    )
    current = (
        *previous,
        _entry(1, 1, catalog_module._MAX_DECISION_LINEAGE_SAMPLES + 1),
    )
    reads = 0

    def fail_read(*_args: object, **_kwargs: object) -> tuple[str, ...]:
        nonlocal reads
        reads += 1
        raise AssertionError("oversized suffix must be rejected before reading")

    monkeypatch.setattr(catalog_module, "_read_decision_lineage", fail_read)

    with pytest.raises(RuntimeError, match="bounded sample budget"):
        index.sync(catalog_module._DecisionCatalog(path, {}, current))
    assert reads == 0


def test_cold_equal_length_rebind_checks_both_catalog_boundaries() -> None:
    previous = (_entry(0, 0), _entry(1, 1), _entry(2, 2))
    replacement = (
        _entry(0, 0, segment_id="changed"),
        previous[1],
        previous[2],
    )

    with pytest.raises(ValueError, match="catalog prefix changed"):
        selection_module._catalog_delta(
            previous,
            replacement,
            allow_rebind=True,
        )


def test_bounded_publish_warm_check_does_not_slice_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = Path("/synthetic/catalog.json")
    previous = tuple(_entry(index, index) for index in range(4096))
    current = _NoSliceEntries((*previous, _entry(4096, 4096)))
    index = catalog_module._DecisionLineageIndex(
        path=path,
        entries=previous,
        sample_ids={f"sample-{value}" for value in range(4096)},
    )
    catalog = catalog_module._DecisionCatalog(path, {}, current)
    called = False

    def sync(_catalog: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        return None

    monkeypatch.setattr(index, "sync", sync)
    catalog_module._sync_lineage_for_publish(
        index,
        catalog,
        allow_scan=False,
        allow_append=True,
    )
    assert called
