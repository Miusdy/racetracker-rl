"""metrics.py 单元测试：成功率、Wilson 区间、回合汇总与多种子聚合。"""

from __future__ import annotations

import math

import pytest

from racetrack_rl.utils.metrics import (
    aggregate_seeds,
    evaluate_episodes,
    mean_std,
    success_rate,
    wilson_interval,
)


def test_success_rate_basic():
    assert success_rate(0, 10) == 0.0
    assert success_rate(10, 10) == 1.0
    assert success_rate(3, 4) == pytest.approx(0.75)


@pytest.mark.parametrize(
    "successes,n",
    [(0, 0), (1, 0), (-1, 10), (11, 10), (True, 10), (1, 10.0)],
)
def test_success_rate_invalid(successes, n):
    with pytest.raises(ValueError):
        success_rate(successes, n)


def test_wilson_interval_known_value():
    low, high = wilson_interval(80, 100)
    assert low == pytest.approx(0.7112, abs=1e-3)
    assert high == pytest.approx(0.8666, abs=1e-3)
    assert low < 0.8 < high


def test_wilson_interval_boundaries_and_symmetry():
    low0, high0 = wilson_interval(0, 10)
    assert low0 == 0.0
    assert 0.0 < high0 < 1.0

    low1, high1 = wilson_interval(10, 10)
    assert high1 == 1.0
    assert 0.0 < low1 < 1.0

    low, high = wilson_interval(5, 10)
    assert low + high == pytest.approx(1.0)
    assert 0.0 < low < 0.5 < high < 1.0

    # 不同置信水平：z 越大区间越宽
    narrow_low, narrow_high = wilson_interval(50, 100, z=1.0)
    wide_low, wide_high = wilson_interval(50, 100, z=2.576)
    assert wide_low < narrow_low < 0.5 < narrow_high < wide_high


@pytest.mark.parametrize(
    "successes,n,z",
    [(0, 0, 1.96), (6, 5, 1.96), (5, 5, 0.0), (5, 5, -1.0), (5, 5, True)],
)
def test_wilson_interval_invalid(successes, n, z):
    with pytest.raises(ValueError):
        wilson_interval(successes, n, z=z)


def test_mean_std_sample_and_single():
    mean, std = mean_std([1.0, 2.0, 3.0, 4.0])
    assert mean == pytest.approx(2.5)
    assert std == pytest.approx(math.sqrt(5.0 / 3.0))

    assert mean_std([5.0]) == (5.0, 0.0)
    assert mean_std([0.8, 0.85, 0.75]) == pytest.approx((0.8, 0.05))

    with pytest.raises(ValueError):
        mean_std([])


def test_evaluate_episodes_full_summary():
    episodes = [
        {"success": True, "return": 100.0, "steps": 100, "crashed": False},
        {"success": True, "return": 120.0, "steps": 120, "crashed": False},
        {"success": False, "return": -10.0, "steps": 40, "crashed": True},
        {"success": True, "return": 90.0, "steps": 90, "crashed": False},
    ]

    summary = evaluate_episodes(episodes)

    assert summary["n_episodes"] == 4
    assert summary["successes"] == 3
    assert summary["success_rate"] == pytest.approx(0.75)
    assert summary["mean_return"] == pytest.approx(75.0)
    assert summary["std_return"] == pytest.approx(math.sqrt(10100.0 / 3.0))
    assert summary["mean_steps"] == pytest.approx(87.5)
    assert summary["crash_rate"] == pytest.approx(0.25)
    low, high = wilson_interval(3, 4)
    assert summary["success_ci_low"] == pytest.approx(low)
    assert summary["success_ci_high"] == pytest.approx(high)
    assert summary["success_ci_low"] <= summary["success_rate"] <= summary["success_ci_high"]


def test_evaluate_episodes_without_optional_fields():
    summary = evaluate_episodes(
        [{"success": True, "return": 1.0}, {"success": False, "return": 0.0}]
    )
    assert summary["success_rate"] == pytest.approx(0.5)
    assert summary["mean_steps"] is None
    assert summary["crash_rate"] is None


def test_evaluate_episodes_missing_required_fields():
    with pytest.raises(ValueError, match="success"):
        evaluate_episodes([{"return": 1.0}])
    with pytest.raises(ValueError, match="return"):
        evaluate_episodes([{"success": True}])
    with pytest.raises(ValueError):
        evaluate_episodes([])


def test_evaluate_episodes_lateral_summary():
    episodes = [
        {"success": True, "return": 1.0, "mean_abs_lateral": 0.2, "max_abs_lateral": 0.4},
        {"success": True, "return": 2.0, "mean_abs_lateral": 0.4, "max_abs_lateral": 0.9},
    ]
    summary = evaluate_episodes(episodes)
    assert summary["mean_abs_lateral"] == pytest.approx(0.3)
    assert summary["max_abs_lateral"] == pytest.approx(0.9)


def test_evaluate_episodes_lateral_missing_partial_or_none():
    missing = evaluate_episodes([{"success": True, "return": 1.0}])
    assert missing["mean_abs_lateral"] is None
    assert missing["max_abs_lateral"] is None

    partial = evaluate_episodes([
        {"success": True, "return": 1.0, "mean_abs_lateral": 0.2},
        {"success": True, "return": 2.0},
    ])
    assert partial["mean_abs_lateral"] is None
    assert partial["max_abs_lateral"] is None

    explicit_none = evaluate_episodes([
        {"success": True, "return": 1.0, "mean_abs_lateral": None, "max_abs_lateral": 0.5},
    ])
    assert explicit_none["mean_abs_lateral"] is None
    assert explicit_none["max_abs_lateral"] == pytest.approx(0.5)


def test_evaluate_episodes_full_summary_has_lateral_keys():
    summary = evaluate_episodes([{"success": True, "return": 1.0}])
    assert set(summary) >= {"mean_abs_lateral", "max_abs_lateral"}


def test_aggregate_seeds_mean_std():
    summaries = [
        {"success_rate": 0.7, "mean_return": 50.0, "mean_steps": 100.0},
        {"success_rate": 0.8, "mean_return": 60.0, "mean_steps": 110.0},
        {"success_rate": 0.9, "mean_return": 70.0, "mean_steps": 120.0},
    ]

    agg = aggregate_seeds(summaries)

    assert agg["n_seeds"] == 3
    assert agg["success_rate_mean"] == pytest.approx(0.8)
    assert agg["success_rate_std"] == pytest.approx(0.1)
    assert agg["mean_return_mean"] == pytest.approx(60.0)
    assert agg["mean_return_std"] == pytest.approx(10.0)
    assert agg["mean_steps_mean"] == pytest.approx(110.0)
    assert agg["mean_steps_std"] == pytest.approx(10.0)


def test_aggregate_seeds_skips_all_missing_keys_and_single_seed():
    summaries = [
        {"success_rate": 0.8, "mean_return": 60.0, "mean_steps": None},
        {"success_rate": 0.9, "mean_return": 70.0, "mean_steps": None},
    ]
    agg = aggregate_seeds(summaries)
    assert agg["n_seeds"] == 2
    assert "mean_steps_mean" not in agg
    assert agg["success_rate_mean"] == pytest.approx(0.85)

    single = aggregate_seeds([{"success_rate": 1.0, "mean_return": 10.0}])
    assert single["success_rate_mean"] == 1.0
    assert single["success_rate_std"] == 0.0

    with pytest.raises(ValueError):
        aggregate_seeds([])
