"""E0 随机策略基线：在固定种子上统计撞墙步数、是否到达终点与平均回报。

用法（仓库根目录执行）::

    python scripts/baseline_random.py --episodes 100 --seeds 0,1,2
    python scripts/baseline_random.py --track easy --episodes 20 --out results/random_baseline_easy.csv

说明
----
* 每组 ``(seed, episode)`` 使用 ``numpy.random.default_rng(seed)`` 独立采样离散动作，
  保证同种子完全可复现。
* 奖励使用与 ``Background.md`` §4.5 一致的**无塑形**基础奖励（存活 +0.1、前进
  ``0.5·(v/vmax)·cos(误差)``、终点 +100、撞墙 -10），仅用于 E0 的“平均回报”口径；
  Issue #4 的正式 ``RewardFunction`` 合并后，可切换为正式实现（``--reward-module``）。
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# 允许直接以脚本方式运行：python scripts/baseline_random.py
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from racetrack_rl.envs.race_env import RaceEnv  # noqa: E402
from racetrack_rl.envs.track import available_tracks, make_track  # noqa: E402


class BaselineReward:
    """无塑形基础奖励桩（与 Background.md §4.5 的基础分量一致）。

    正式奖励函数由 ``racetrack_rl/envs/rewards.py``（Issue #4）提供；在它合并前，
    本脚本用这个最小实现保证 E0 可独立复现。
    """

    ALIVE_REWARD = 0.1
    FORWARD_COEF = 0.5
    GOAL_REWARD = 100.0
    CRASH_PENALTY = -10.0

    def __init__(self, v_max: float = 8.0) -> None:
        self.v_max = float(v_max)
        self.track = None

    def reset(self, track) -> None:
        self.track = track

    def compute(self, obs, action, next_obs, terminated, truncated, info) -> tuple[float, dict[str, float]]:
        collision = bool(info.get("collision", False))
        success = bool(info.get("success", False))
        speed = float(info.get("speed", 0.0))
        heading_error = float(info.get("heading_error", 0.0))

        alive = 0.0 if collision else self.ALIVE_REWARD
        forward = self.FORWARD_COEF * (speed / self.v_max) * math.cos(heading_error)
        if success:
            terminal = self.GOAL_REWARD
        elif collision:
            terminal = self.CRASH_PENALTY
        else:
            terminal = 0.0
        components = {"alive": alive, "forward": forward, "terminal": terminal, "shaping": 0.0}
        return alive + forward + terminal, components


def parse_seeds(text: str) -> list[int]:
    seeds = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not seeds:
        raise argparse.ArgumentTypeError("seeds 不能为空，例如 0,1,2")
    return seeds


def run_baseline(
    track_id: str = "medium",
    seeds: list[int] | None = None,
    episodes: int = 100,
    max_steps: int = 1000,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """运行随机策略基线，返回逐回合记录列表。"""
    seeds = [0, 1, 2] if seeds is None else seeds
    track = make_track(track_id)
    rows: list[dict[str, Any]] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        reward_fn = BaselineReward(v_max=8.0)
        env = RaceEnv(track, reward_fn, action_mode="discrete5", max_steps=max_steps)
        n_actions = int(env.action_space.n)

        for episode in range(episodes):
            env.reset(seed=int(seed) * 100_000 + episode)
            total_return = 0.0
            steps = 0
            while True:
                action = int(rng.integers(0, n_actions))
                _obs, reward, terminated, truncated, info = env.step(action)
                total_return += float(reward)
                steps += 1
                if terminated or truncated:
                    break
            reason = str(info["terminal_reason"])
            rows.append(
                {
                    "seed": int(seed),
                    "episode": int(episode),
                    "track_id": track_id,
                    "success": int(reason == "goal"),
                    "terminal_reason": reason,
                    "steps": int(steps),
                    "crash_step": int(steps) if reason == "crash" else "",
                    "total_return": round(total_return, 4),
                }
            )
        env.close()
        if verbose:
            seed_rows = [r for r in rows if r["seed"] == seed]
            print(f"[seed {seed}] 完成 {episodes} 回合")
    return rows


def write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "seed",
        "episode",
        "track_id",
        "success",
        "terminal_reason",
        "steps",
        "crash_step",
        "total_return",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]], seeds: list[int]) -> list[dict[str, Any]]:
    """按种子与总体汇总成功率、平均回报、撞墙率、超时率、平均步数。"""
    summary: list[dict[str, Any]] = []
    groups: list[tuple[str, list[dict[str, Any]]]] = [
        (f"seed={seed}", [r for r in rows if r["seed"] == seed]) for seed in seeds
    ]
    groups.append(("overall", rows))
    for name, group in groups:
        n = len(group)
        if n == 0:
            continue
        success_rate = sum(r["success"] for r in group) / n
        crash_rate = sum(r["terminal_reason"] == "crash" for r in group) / n
        timeout_rate = sum(r["terminal_reason"] == "timeout" for r in group) / n
        mean_steps = sum(r["steps"] for r in group) / n
        mean_return = sum(r["total_return"] for r in group) / n
        crash_steps = [r["steps"] for r in group if r["terminal_reason"] == "crash"]
        mean_crash_step = sum(crash_steps) / len(crash_steps) if crash_steps else float("nan")
        summary.append(
            {
                "group": name,
                "episodes": n,
                "success_rate": round(success_rate, 4),
                "crash_rate": round(crash_rate, 4),
                "timeout_rate": round(timeout_rate, 4),
                "mean_steps": round(mean_steps, 2),
                "mean_crash_step": "" if not crash_steps else round(mean_crash_step, 2),
                "mean_return": round(mean_return, 3),
            }
        )
    return summary


def write_summary_csv(summary: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "group",
        "episodes",
        "success_rate",
        "crash_rate",
        "timeout_rate",
        "mean_steps",
        "mean_crash_step",
        "mean_return",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)


def format_summary_table(summary: list[dict[str, Any]]) -> str:
    header = (
        f"{'group':<10} {'episodes':>8} {'success':>8} {'crash':>7} {'timeout':>8} "
        f"{'steps':>7} {'crash_step':>10} {'return':>8}"
    )
    lines = [header, "-" * len(header)]
    for row in summary:
        lines.append(
            f"{row['group']:<10} {row['episodes']:>8} {row['success_rate']:>8.2%} "
            f"{row['crash_rate']:>7.2%} {row['timeout_rate']:>8.2%} {row['mean_steps']:>7.2f} "
            f"{str(row['mean_crash_step']):>10} {row['mean_return']:>8.3f}"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="E0 随机策略基线（二维赛道赛车）")
    parser.add_argument(
        "--track", default="medium", choices=available_tracks(), help="评测赛道 ID（默认 medium）"
    )
    parser.add_argument("--episodes", type=int, default=100, help="每个种子的回合数（默认 100）")
    parser.add_argument("--seeds", type=parse_seeds, default=[0, 1, 2], help="逗号分隔的随机种子")
    parser.add_argument("--max-steps", type=int, default=1000, help="每回合最大步数")
    parser.add_argument(
        "--out", type=Path, default=Path("results/random_baseline.csv"), help="逐回合 CSV 输出路径"
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("results/random_baseline_summary.csv"),
        help="汇总 CSV 输出路径",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.episodes < 1:
        raise SystemExit("--episodes 必须 >= 1")
    rows = run_baseline(
        track_id=args.track,
        seeds=args.seeds,
        episodes=args.episodes,
        max_steps=args.max_steps,
    )
    write_csv(rows, args.out)
    summary = summarize(rows, args.seeds)
    write_summary_csv(summary, args.summary_out)
    print(format_summary_table(summary))
    print(f"\n逐回合结果: {args.out}\n汇总结果:   {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
