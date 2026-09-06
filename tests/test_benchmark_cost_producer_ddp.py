from __future__ import annotations

import sys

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
