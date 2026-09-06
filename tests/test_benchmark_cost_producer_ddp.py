from __future__ import annotations

import sys
from typing import Any, cast

import pytest

from scripts.benchmark_cost_producer_ddp import (
    measure_loader,
    parse_args,
    request_delta,
)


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
