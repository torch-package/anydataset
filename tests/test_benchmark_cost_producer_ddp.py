from __future__ import annotations

import sys

import pytest

from scripts.benchmark_cost_producer_ddp import parse_args, request_delta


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

    assert request_delta(before, after) == {
        "requests": 4,
        "immediate_hits": 3,
        "waited_misses": 1,
        "max_wait_seconds": 0.75,
        "first_wait_request": 1,
        "first_immediate_hit_request": 2,
        "startup_waited_misses": 1,
        "hit_ratio": 0.75,
        "steady_state_waited_misses": 0,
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

    result = request_delta(before, after)

    assert result["startup_waited_misses"] == 5
    assert result["steady_state_waited_misses"] == 0
