from __future__ import annotations

import sys
from typing import Any, cast

import pytest

from anydataset.dataset import LengthBucketStatus
from scripts.benchmark_cost_producer_ddp import (
    FirstPassIndexAudit,
    Measurement,
    first_pass_wait_gate,
    measure_loader,
    parse_args,
    request_delta,
    warm_wait_gate,
)


def test_first_pass_bucket_audit_accepts_exact_reordered_membership() -> None:
    audit = FirstPassIndexAudit(scope_start=10, expected_samples=5)

    audit.observe((12, 10), (), 0, 0)
    audit.observe((14, 11, 13), (), 0, 0)

    assert audit.reference(bucketed=True) == {
        "batches": 2,
        "samples": 5,
        "expected_samples": 5,
        "unique_samples": 5,
        "missing_count": 0,
        "duplicate_count": 0,
        "out_of_scope_count": 0,
        "membership_complete": True,
        "matches_scope": None,
        "ordering": "length_bucket",
    }


def test_first_pass_bucket_audit_rejects_duplicate_plus_omission() -> None:
    audit = FirstPassIndexAudit(scope_start=10, expected_samples=5)

    audit.observe((10, 11, 12), (), 0, 0)
    audit.observe((12, 14), (), 0, 0)

    reference = audit.reference(bucketed=True)

    assert reference["samples"] == reference["expected_samples"]
    assert reference["unique_samples"] == 4
    assert reference["missing_count"] == 1
    assert reference["duplicate_count"] == 1
    assert reference["out_of_scope_count"] == 0
    assert reference["membership_complete"] is False


def test_first_pass_bucket_audit_rejects_out_of_scope_index() -> None:
    audit = FirstPassIndexAudit(scope_start=10, expected_samples=3)

    audit.observe((10, 11, 13), (), 0, 0)

    reference = audit.reference(bucketed=True)
    assert reference["missing_count"] == 1
    assert reference["duplicate_count"] == 0
    assert reference["out_of_scope_count"] == 1
    assert reference["membership_complete"] is False


def test_first_pass_non_bucket_audit_preserves_canonical_order_check() -> None:
    audit = FirstPassIndexAudit(scope_start=10, expected_samples=3)

    audit.observe((11, 10, 12), (), 0, 0)

    reference = audit.reference(bucketed=False)
    assert reference["membership_complete"] is True
    assert reference["matches_scope"] is False
    assert reference["ordering"] == "canonical"


def test_cold_cost_aware_flag_is_opt_in(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_cost_producer_ddp"])
    assert parse_args().cold_cost_aware is False

    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_cost_producer_ddp", "--cold-cost-aware"],
    )
    assert parse_args().cold_cost_aware is True


def test_bucket_and_repeated_warm_options_validate(monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_cost_producer_ddp",
            "--cold-bucket",
            "--length-bucket-pool-size",
            "128",
            "--length-bucket-prefetch-pools",
            "2",
            "--warm-trials",
            "3",
            "--warm-reverse",
        ],
    )
    args = parse_args()
    assert args.cold_bucket is True
    assert args.length_bucket_pool_size == 128
    assert args.length_bucket_prefetch_pools == 2
    assert args.warm_trials == 3
    assert args.warm_reverse is True


@pytest.mark.parametrize(
    "argv, message",
    [
        (
            ["benchmark_cost_producer_ddp", "--cold-bucket"],
            "cold-bucket requires",
        ),
        (
            [
                "benchmark_cost_producer_ddp",
                "--length-bucket-pool-size",
                "0",
                "--length-bucket-prefetch-pools",
                "0",
            ],
            "length-bucket-prefetch-pools must be positive",
        ),
        (
            ["benchmark_cost_producer_ddp", "--warm-trials", "0"],
            "warm-trials must be positive",
        ),
    ],
)
def test_bucket_and_warm_options_reject_invalid_values(
    monkeypatch, argv, message
) -> None:
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        parse_args()


def test_request_delta_separates_allowed_first_wait_from_steady_state() -> None:
    before = {
        "requests": 0,
        "immediate_hits": 0,
        "waited_misses": 0,
        "max_wait_seconds": 0.0,
        "first_wait_request": None,
        "first_immediate_hit_request": None,
    }
    after = {
        "requests": 4,
        "immediate_hits": 3,
        "waited_misses": 1,
        "max_wait_seconds": 0.75,
        "first_wait_request": 1,
        "first_immediate_hit_request": 2,
    }

    assert request_delta(
        before,
        after,
        first_yield_request_count=1,
        first_yield_waited_miss_count=1,
    ) == {
        "requests": 4,
        "immediate_hits": 3,
        "waited_misses": 1,
        "max_wait_seconds": 0.75,
        "first_wait_request": 1,
        "first_immediate_hit_request": 2,
        "first_yield_request_count": 1,
        "first_yield_waited_miss_count": 1,
        "pre_first_yield_waited_misses": 1,
        "hit_ratio": 0.75,
        "post_first_yield_waited_misses": 0,
        "wait_events": [],
        "wait_events_dropped": 0,
    }


def test_request_delta_allows_contiguous_startup_ramp_up() -> None:
    before = {
        "requests": 0,
        "immediate_hits": 0,
        "waited_misses": 0,
        "max_wait_seconds": 0.0,
        "first_wait_request": None,
        "first_immediate_hit_request": None,
    }
    after = {
        "requests": 8,
        "immediate_hits": 3,
        "waited_misses": 5,
        "max_wait_seconds": 1.0,
        "first_wait_request": 1,
        "first_immediate_hit_request": 6,
    }

    result = request_delta(
        before,
        after,
        first_yield_request_count=5,
        first_yield_waited_miss_count=5,
    )

    assert result["pre_first_yield_waited_misses"] == 5
    assert result["post_first_yield_waited_misses"] == 0


def test_request_delta_uses_first_yield_not_first_immediate_hit() -> None:
    before = {"requests": 0, "immediate_hits": 0, "waited_misses": 0}
    after = {
        "requests": 8,
        "immediate_hits": 4,
        "waited_misses": 4,
        "max_wait_seconds": 0.5,
        "first_wait_request": 1,
        "first_immediate_hit_request": 2,
        "wait_events": (
            {
                "index": 0,
                "scope_position": 0,
                "request_number": 1,
                "elapsed_seconds": 0.2,
                "published_count_at_miss": 0,
                "published_count_at_resolve": 2,
                "published_count_delta": 2,
                "producer_position_at_miss": 0,
                "producer_position_at_resolve": 2,
                "position_gap_at_miss": 1,
                "position_gap_at_resolve": -1,
                "publication_buffer_count_at_miss": 0,
                "producer_stage_at_miss": "cost_row",
            },
            {
                "index": 4,
                "scope_position": 4,
                "request_number": 5,
                "elapsed_seconds": 0.5,
                "published_count_at_miss": 4,
                "published_count_at_resolve": 6,
                "published_count_delta": 2,
                "producer_position_at_miss": 4,
                "producer_position_at_resolve": 6,
                "position_gap_at_miss": 1,
                "position_gap_at_resolve": -1,
                "publication_buffer_count_at_miss": 0,
                "producer_stage_at_miss": "cost_row",
            },
        ),
        "wait_events_dropped": 2,
    }

    result = request_delta(
        before,
        after,
        first_yield_request_count=4,
        first_yield_waited_miss_count=3,
    )

    assert result["pre_first_yield_waited_misses"] == 3
    assert result["post_first_yield_waited_misses"] == 1
    assert result["wait_events"] == list(after["wait_events"])
    assert result["wait_events_dropped"] == 2


def test_measure_loader_snapshots_reader_counters_at_first_yield() -> None:
    class Reader:
        request_count = 0
        wait_count = 0
        waited_miss_count = 0
        wait_total_seconds = 0.0

        def status(self):
            return self

    reader = Reader()

    class Loader:
        def __iter__(self):
            reader.request_count = 4
            reader.wait_count = 3
            reader.waited_miss_count = 3
            reader.wait_total_seconds = 0.3
            yield 2
            reader.request_count = 6
            reader.wait_count = 4
            reader.waited_miss_count = 4
            reader.wait_total_seconds = 0.5
            yield 2

    result = measure_loader(Loader(), cast(Any, reader), plan_only=False)

    assert result.first_yield_request_count == 4
    assert result.first_yield_wait_count == 3
    assert result.first_yield_waited_miss_count == 3
    assert result.wait_count_delta == 4
    assert result.wait_seconds_delta == pytest.approx(0.5)


def test_bucket_gate_ignores_speculative_reader_waits_after_first_yield() -> None:
    class Reader:
        request_count = 0
        wait_count = 0
        waited_miss_count = 0
        wait_total_seconds = 0.0

        def status(self):
            return self

    class Telemetry:
        current = LengthBucketStatus()

        def status(self) -> LengthBucketStatus:
            return self.current

    reader = Reader()
    telemetry = Telemetry()

    class Loader:
        def __iter__(self):
            reader.request_count = 2
            reader.wait_count = 1
            reader.waited_miss_count = 1
            reader.wait_total_seconds = 0.2
            telemetry.current = LengthBucketStatus(
                demand_count=1,
                blocked_at_demand_count=1,
                demand_wait_total_seconds=0.2,
                demand_wait_max_seconds=0.2,
            )
            yield 2
            # The executor waits speculatively for two later pools, but both
            # futures are ready by the time the foreground planner needs them.
            reader.request_count = 6
            reader.wait_count = 3
            reader.waited_miss_count = 3
            reader.wait_total_seconds = 0.6
            telemetry.current = LengthBucketStatus(
                demand_count=3,
                ready_at_demand_count=2,
                blocked_at_demand_count=1,
                demand_wait_total_seconds=0.2,
                demand_wait_max_seconds=0.2,
            )
            yield 2

    result = measure_loader(
        Loader(),
        cast(Any, reader),
        plan_only=False,
        bucket_telemetry=cast(Any, telemetry),
    )
    requests = {
        "pre_first_yield_waited_misses": 1,
        "post_first_yield_waited_misses": 2,
    }

    assert result.pre_first_yield_bucket_blocked_at_demand_count == 1
    assert result.post_first_yield_bucket_blocked_at_demand_count == 0
    assert result.post_first_yield_bucket_demand_wait_seconds == 0.0
    assert result.bucket_pool_demand_wait_max_seconds == pytest.approx(0.2)
    assert result.pre_first_yield_bucket_demand_wait_max_seconds == pytest.approx(0.2)
    assert result.post_first_yield_bucket_demand_wait_max_seconds == 0.0
    assert result.bucket_status_at_first_yield == LengthBucketStatus(
        demand_count=1,
        blocked_at_demand_count=1,
        demand_wait_total_seconds=0.2,
        demand_wait_max_seconds=0.2,
    )
    assert result.bucket_status_after == telemetry.current
    assert first_pass_wait_gate(
        cold_bucket=True,
        measurement=result,
        request_telemetry=requests,
    ) == {
        "source": "length_bucket_foreground_demand",
        "first_yield_observed": True,
        "demand_count": 3,
        "pre_first_yield_demand_count": 1,
        "post_first_yield_demand_count": 2,
        "pre_first_yield_count": 1,
        "post_first_yield_count": 0,
        "post_first_yield_wait_seconds": 0.0,
        "post_first_yield_wait_max_seconds": 0.0,
        "failed_count": 0,
        "cancelled_count": 0,
        "outcomes_complete": True,
        "boundary_complete": True,
        "steady_state_observed": True,
        "passed": True,
    }


def test_bucket_gate_rejects_consumer_visible_demand_after_first_yield() -> None:
    class Telemetry:
        current = LengthBucketStatus()

        def status(self) -> LengthBucketStatus:
            return self.current

    telemetry = Telemetry()

    class Loader:
        def __iter__(self):
            telemetry.current = LengthBucketStatus(
                demand_count=1,
                blocked_at_demand_count=1,
                demand_wait_total_seconds=0.2,
                demand_wait_max_seconds=0.2,
            )
            yield 1
            telemetry.current = LengthBucketStatus(
                demand_count=2,
                blocked_at_demand_count=2,
                demand_wait_total_seconds=0.7,
                demand_wait_max_seconds=0.5,
            )
            yield 1

    result = measure_loader(
        Loader(),
        None,
        plan_only=False,
        bucket_telemetry=cast(Any, telemetry),
    )
    gate = first_pass_wait_gate(
        cold_bucket=True,
        measurement=result,
        request_telemetry={
            "pre_first_yield_waited_misses": 0,
            "post_first_yield_waited_misses": 0,
        },
    )

    assert result.post_first_yield_bucket_blocked_at_demand_count == 1
    assert result.post_first_yield_bucket_demand_wait_seconds == pytest.approx(0.5)
    assert result.bucket_pool_demand_wait_max_seconds == pytest.approx(0.5)
    assert result.pre_first_yield_bucket_demand_wait_max_seconds == pytest.approx(0.2)
    assert result.post_first_yield_bucket_demand_wait_max_seconds == pytest.approx(0.5)
    assert gate["post_first_yield_count"] == 1
    assert gate["post_first_yield_wait_max_seconds"] == pytest.approx(0.5)
    assert gate["passed"] is False


def test_bucket_measurement_does_not_invent_interval_max_from_cumulative_status() -> (
    None
):
    class Telemetry:
        current = LengthBucketStatus(
            demand_count=1,
            blocked_at_demand_count=1,
            demand_wait_total_seconds=0.8,
            demand_wait_max_seconds=0.8,
        )

        def status(self) -> LengthBucketStatus:
            return self.current

    telemetry = Telemetry()

    class Loader:
        def __iter__(self):
            telemetry.current = LengthBucketStatus(
                demand_count=2,
                blocked_at_demand_count=2,
                demand_wait_total_seconds=1.1,
                # The new 0.3 second wait is hidden by the earlier 0.8 max.
                demand_wait_max_seconds=0.8,
            )
            yield 1

    result = measure_loader(
        Loader(),
        None,
        plan_only=False,
        bucket_telemetry=cast(Any, telemetry),
    )

    assert result.bucket_pool_demand_wait_seconds_delta == pytest.approx(0.3)
    assert result.bucket_pool_demand_wait_max_seconds is None
    assert result.pre_first_yield_bucket_demand_wait_max_seconds is None
    assert result.post_first_yield_bucket_demand_wait_max_seconds == 0.0


def test_empty_bucket_measurement_does_not_pass_without_first_yield() -> None:
    class Telemetry:
        def status(self) -> LengthBucketStatus:
            return LengthBucketStatus()

    result = measure_loader(
        [],
        None,
        plan_only=False,
        bucket_telemetry=cast(Any, Telemetry()),
    )
    gate = first_pass_wait_gate(
        cold_bucket=True,
        measurement=result,
        request_telemetry={
            "pre_first_yield_waited_misses": 0,
            "post_first_yield_waited_misses": 0,
        },
    )

    assert result.first_yield_s is None
    assert result.bucket_telemetry_available is True
    assert result.bucket_pool_demand_count_delta == 0
    assert gate["first_yield_observed"] is False
    assert gate["steady_state_observed"] is False
    assert gate["passed"] is False


def test_nonempty_bucket_measurement_does_not_pass_zero_demand_telemetry() -> None:
    class Telemetry:
        def status(self) -> LengthBucketStatus:
            return LengthBucketStatus()

    result = measure_loader(
        [1],
        None,
        plan_only=False,
        bucket_telemetry=cast(Any, Telemetry()),
    )
    gate = first_pass_wait_gate(
        cold_bucket=True,
        measurement=result,
        request_telemetry={
            "pre_first_yield_waited_misses": 0,
            "post_first_yield_waited_misses": 0,
        },
    )

    assert result.first_yield_s is not None
    assert gate["demand_count"] == 0
    assert gate["post_first_yield_demand_count"] == 0
    assert gate["steady_state_observed"] is False
    assert gate["passed"] is False


def test_bucket_gate_requires_post_first_yield_demand_coverage() -> None:
    class Telemetry:
        current = LengthBucketStatus()

        def status(self) -> LengthBucketStatus:
            return self.current

    telemetry = Telemetry()

    class Loader:
        def __iter__(self):
            telemetry.current = LengthBucketStatus(
                demand_count=1,
                ready_at_demand_count=1,
            )
            yield 1
            yield 1

    result = measure_loader(
        Loader(),
        None,
        plan_only=False,
        bucket_telemetry=cast(Any, telemetry),
    )
    gate = first_pass_wait_gate(
        cold_bucket=True,
        measurement=result,
        request_telemetry={
            "pre_first_yield_waited_misses": 0,
            "post_first_yield_waited_misses": 0,
        },
    )

    assert gate["demand_count"] == 1
    assert gate["pre_first_yield_demand_count"] == 1
    assert gate["post_first_yield_demand_count"] == 0
    assert gate["boundary_complete"] is True
    assert gate["steady_state_observed"] is False
    assert gate["passed"] is False


@pytest.mark.parametrize("reader_post_waits", [0, 2])
def test_non_bucket_gate_continues_to_use_reader_waits(reader_post_waits: int) -> None:
    measurement = Measurement(0.1, 0.01, 2, 1, 20.0)
    gate = first_pass_wait_gate(
        cold_bucket=False,
        measurement=measurement,
        request_telemetry={
            "requests": 3,
            "first_yield_request_count": 1,
            "pre_first_yield_waited_misses": 1,
            "post_first_yield_waited_misses": reader_post_waits,
        },
    )

    assert gate["source"] == "reader_request"
    assert gate["post_first_yield_request_count"] == 2
    assert gate["steady_state_observed"] is True
    assert gate["post_first_yield_count"] == reader_post_waits
    assert gate["passed"] is (reader_post_waits == 0)


def test_non_bucket_gate_requires_first_yield_and_later_request_coverage() -> None:
    no_first_yield = first_pass_wait_gate(
        cold_bucket=False,
        measurement=Measurement(0.1, None, 0, 0, 0.0),
        request_telemetry={
            "requests": 0,
            "first_yield_request_count": None,
            "pre_first_yield_waited_misses": 0,
            "post_first_yield_waited_misses": 0,
        },
    )
    no_later_requests = first_pass_wait_gate(
        cold_bucket=False,
        measurement=Measurement(0.1, 0.01, 2, 1, 20.0),
        request_telemetry={
            "requests": 2,
            "first_yield_request_count": 2,
            "pre_first_yield_waited_misses": 0,
            "post_first_yield_waited_misses": 0,
        },
    )

    assert no_first_yield["first_yield_observed"] is False
    assert no_first_yield["boundary_complete"] is False
    assert no_first_yield["passed"] is False
    assert no_later_requests["first_yield_observed"] is True
    assert no_later_requests["boundary_complete"] is True
    assert no_later_requests["post_first_yield_request_count"] == 0
    assert no_later_requests["steady_state_observed"] is False
    assert no_later_requests["passed"] is False


def test_bucket_gate_requires_explicit_telemetry() -> None:
    with pytest.raises(RuntimeError, match="requires foreground bucket telemetry"):
        first_pass_wait_gate(
            cold_bucket=True,
            measurement=Measurement(0.1, None, 0, 0, 0.0),
            request_telemetry={
                "pre_first_yield_waited_misses": 0,
                "post_first_yield_waited_misses": 0,
            },
        )


@pytest.mark.parametrize(
    ("failed_count", "cancelled_count"),
    [(1, 0), (0, 1)],
)
def test_bucket_gate_rejects_failed_or_cancelled_demand(
    failed_count: int,
    cancelled_count: int,
) -> None:
    measurement = Measurement(
        0.1,
        0.01,
        2,
        1,
        20.0,
        bucket_telemetry_available=True,
        bucket_pool_demand_count_delta=1,
        bucket_pool_failed_demand_count_delta=failed_count,
        bucket_pool_cancelled_demand_count_delta=cancelled_count,
        post_first_yield_bucket_demand_count=1,
    )

    gate = first_pass_wait_gate(
        cold_bucket=True,
        measurement=measurement,
        request_telemetry={
            "pre_first_yield_waited_misses": 0,
            "post_first_yield_waited_misses": 0,
        },
    )

    assert gate["failed_count"] == failed_count
    assert gate["cancelled_count"] == cancelled_count
    assert gate["outcomes_complete"] is True
    assert gate["boundary_complete"] is True
    assert gate["steady_state_observed"] is True
    assert gate["passed"] is False


def test_bucket_gate_rejects_unclassified_demand() -> None:
    measurement = Measurement(
        0.1,
        0.01,
        2,
        1,
        20.0,
        bucket_telemetry_available=True,
        bucket_pool_demand_count_delta=1,
        post_first_yield_bucket_demand_count=1,
    )

    gate = first_pass_wait_gate(
        cold_bucket=True,
        measurement=measurement,
        request_telemetry={
            "pre_first_yield_waited_misses": 0,
            "post_first_yield_waited_misses": 0,
        },
    )

    assert gate["outcomes_complete"] is False
    assert gate["boundary_complete"] is True
    assert gate["steady_state_observed"] is True
    assert gate["passed"] is False


def test_warm_bucket_gate_ignores_speculative_reader_waits() -> None:
    measurement = Measurement(
        0.1,
        0.01,
        2,
        1,
        20.0,
        wait_count_delta=3,
        wait_seconds_delta=0.5,
        bucket_telemetry_available=True,
        bucket_pool_demand_count_delta=2,
        bucket_pool_ready_at_demand_count_delta=2,
    )

    gate = warm_wait_gate(bucketed=True, measurement=measurement)

    assert gate["source"] == "length_bucket_foreground_demand"
    assert gate["outcomes_complete"] is True
    assert gate["passed"] is True


@pytest.mark.parametrize(
    ("failed", "cancelled", "ready", "passed"),
    [
        (1, 0, 0, False),
        (0, 1, 0, False),
        (0, 0, 0, False),
        (0, 0, 1, True),
    ],
)
def test_warm_bucket_gate_requires_complete_successful_outcomes(
    failed: int,
    cancelled: int,
    ready: int,
    passed: bool,
) -> None:
    measurement = Measurement(
        0.1,
        0.01,
        1,
        1,
        10.0,
        bucket_telemetry_available=True,
        bucket_pool_demand_count_delta=1,
        bucket_pool_ready_at_demand_count_delta=ready,
        bucket_pool_failed_demand_count_delta=failed,
        bucket_pool_cancelled_demand_count_delta=cancelled,
    )

    assert warm_wait_gate(bucketed=True, measurement=measurement)["passed"] is passed


def test_warm_bucket_gate_requires_demand_for_nonempty_measurement() -> None:
    measurement = Measurement(
        0.1,
        0.01,
        1,
        1,
        10.0,
        bucket_telemetry_available=True,
    )

    gate = warm_wait_gate(bucketed=True, measurement=measurement)

    assert gate["outcomes_complete"] is True
    assert gate["demand_coverage"] is False
    assert gate["passed"] is False


def test_warm_non_bucket_gate_uses_reader_waits() -> None:
    clean = Measurement(0.1, 0.01, 1, 1, 10.0)
    waited = Measurement(
        0.1,
        0.01,
        1,
        1,
        10.0,
        wait_count_delta=1,
        wait_seconds_delta=0.1,
    )

    assert warm_wait_gate(bucketed=False, measurement=clean)["passed"] is True
    assert warm_wait_gate(bucketed=False, measurement=waited)["passed"] is False
