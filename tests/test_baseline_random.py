"""E0 随机基线脚本单测：奖励桩分量、抽样可复现与 CSV 输出。"""

from __future__ import annotations

import csv
import math

import pytest

from racetrack_rl.envs.track import make_track
from scripts import baseline_random


def test_baseline_reward_components() -> None:
    reward = baseline_random.BaselineReward(v_max=8.0)
    reward.reset(make_track("straight"))
    info = {"collision": False, "success": False, "speed": 4.0, "heading_error": 0.0}
    total, comp = reward.compute(None, 3, None, False, False, info)
    assert comp["alive"] == pytest.approx(0.1)
    assert comp["forward"] == pytest.approx(0.5 * (4.0 / 8.0) * math.cos(0.0))
    assert comp["terminal"] == 0.0
    assert comp["shaping"] == 0.0
    assert total == pytest.approx(comp["alive"] + comp["forward"] + comp["terminal"])

    # 到达终点：存活 + 前进 + 100
    total_goal, comp_goal = reward.compute(
        None, 3, None, True, False,
        {"collision": False, "success": True, "speed": 8.0, "heading_error": 0.0},
    )
    assert comp_goal["terminal"] == pytest.approx(100.0)
    assert total_goal == pytest.approx(0.1 + 0.5 + 100.0)

    # 撞墙：当步不计存活，terminal = -10
    total_crash, comp_crash = reward.compute(
        None, 0, None, True, False,
        {"collision": True, "success": False, "speed": 3.0, "heading_error": 0.5},
    )
    assert comp_crash["alive"] == 0.0
    assert comp_crash["terminal"] == pytest.approx(-10.0)
    assert total_crash == pytest.approx(0.5 * (3.0 / 8.0) * math.cos(0.5) - 10.0)

    # 超时：按截断计，不给终点/撞墙奖励
    total_timeout, comp_timeout = reward.compute(
        None, 1, None, False, True,
        {"collision": False, "success": False, "speed": 0.0, "heading_error": 0.0},
    )
    assert comp_timeout["terminal"] == 0.0
    assert total_timeout == pytest.approx(0.1)


def test_parse_seeds() -> None:
    import argparse

    assert baseline_random.parse_seeds("0, 1,2") == [0, 1, 2]
    assert baseline_random.parse_seeds("5") == [5]
    with pytest.raises(argparse.ArgumentTypeError):
        baseline_random.parse_seeds(" , ")


def test_run_baseline_is_deterministic() -> None:
    first = baseline_random.run_baseline(
        track_id="straight", seeds=[0], episodes=3, max_steps=40, verbose=False
    )
    second = baseline_random.run_baseline(
        track_id="straight", seeds=[0], episodes=3, max_steps=40, verbose=False
    )
    assert first == second
    assert len(first) == 3
    for row in first:
        assert set(row) == {
            "seed", "episode", "track_id", "success", "terminal_reason",
            "steps", "crash_step", "total_return",
        }
        assert row["track_id"] == "straight"
        assert row["terminal_reason"] in {"goal", "crash", "timeout"}
        assert row["success"] in (0, 1)
        if row["terminal_reason"] == "crash":
            assert row["crash_step"] == row["steps"]
        else:
            assert row["crash_step"] == ""
        assert row["steps"] <= 40
        assert isinstance(row["total_return"], float)


def test_run_baseline_summary_and_csv_output(tmp_path) -> None:
    rows = baseline_random.run_baseline(
        track_id="medium", seeds=[0, 1], episodes=2, max_steps=30, verbose=False
    )
    assert len(rows) == 4
    summary = baseline_random.summarize(rows, [0, 1])
    groups = [row["group"] for row in summary]
    assert groups == ["seed=0", "seed=1", "overall"]
    overall = summary[-1]
    assert overall["episodes"] == 4
    assert 0.0 <= overall["success_rate"] <= 1.0
    assert 0.0 <= overall["crash_rate"] <= 1.0
    assert 0.0 <= overall["timeout_rate"] <= 1.0
    # 三类终止原因互斥且完备
    assert overall["crash_rate"] + overall["timeout_rate"] + overall["success_rate"] == pytest.approx(1.0)

    out = tmp_path / "random_baseline.csv"
    summary_out = tmp_path / "random_baseline_summary.csv"
    rc = baseline_random.main(
        [
            "--track", "straight",
            "--seeds", "0",
            "--episodes", "2",
            "--max-steps", "25",
            "--out", str(out),
            "--summary-out", str(summary_out),
        ]
    )
    assert rc == 0
    assert out.exists() and summary_out.exists()
    with out.open(newline="", encoding="utf-8") as fh:
        reader = list(csv.DictReader(fh))
    assert len(reader) == 2
    assert list(reader[0].keys())[:3] == ["seed", "episode", "track_id"]
    with summary_out.open(newline="", encoding="utf-8") as fh:
        summary_rows = list(csv.DictReader(fh))
    assert [r["group"] for r in summary_rows] == ["seed=0", "overall"]
    assert summary_rows[-1]["episodes"] == "2"
