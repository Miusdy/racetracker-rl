"""Shared helpers for training and evaluation scripts (integrated with team modules)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import yaml

from racetrack_rl.envs.race_env import RaceEnv
from racetrack_rl.envs.rewards import RewardConfig, RewardFunction
from racetrack_rl.envs.track import make_track
from racetrack_rl.utils.metrics import wilson_interval


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment config without strict schema restrictions."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def _reward_config(reward_dict: dict[str, Any]) -> RewardConfig:
    """Map experiment config reward keys to team RewardConfig fields."""
    return RewardConfig(
        alive_reward=float(reward_dict.get("alive_reward", 0.1)),
        forward_coef=float(reward_dict.get("forward_coef", reward_dict.get("forward_coeff", 0.5))),
        goal_reward=float(reward_dict.get("goal_reward", reward_dict.get("finish_reward", 100.0))),
        crash_penalty=float(reward_dict.get("crash_penalty", reward_dict.get("wall_penalty", -10.0))),
        shaping_beta=float(reward_dict.get("shaping_beta", 1.0)),
        gamma=float(reward_dict.get("gamma", 0.99)),
    )


def build_env(
    cfg: dict[str, Any],
    track_id: str | None = None,
    reward_override: dict[str, Any] | None = None,
    action_mode: str | None = None,
    max_steps: int | None = None,
) -> RaceEnv:
    env_cfg = dict(cfg.get("env", {}))
    tid = track_id or env_cfg.get("track_id", "straight")
    track = make_track(str(tid))
    reward_dict = dict(cfg.get("reward", {}))
    if reward_override:
        reward_dict.update(reward_override)
    reward_fn = RewardFunction(_reward_config(reward_dict))
    mode = action_mode or env_cfg.get("action_mode", "discrete5")
    steps = int(max_steps or env_cfg.get("max_steps", 500))
    start_jitter = float(env_cfg.get("start_jitter", 0.6 if env_cfg.get("randomize_start", True) else 0.0))
    return RaceEnv(
        track=track,
        reward_fn=reward_fn,
        action_mode=mode,
        render_mode=None,
        max_steps=steps,
        start_jitter=start_jitter,
    )


def evaluate_policy(
    agent: Any,
    env: RaceEnv,
    episodes: int,
    seed: int = 0,
    randomize_start: bool = True,
    record_curve: bool = False,
) -> dict[str, Any]:
    returns: list[float] = []
    successes: list[bool] = []
    lengths: list[int] = []
    walls = 0
    timeouts = 0
    episode_rows: list[dict[str, Any]] = []
    for ep in range(int(episodes)):
        obs, _ = env.reset(seed=int(seed) * 100003 + ep)
        done = False
        total_reward = 0.0
        steps = 0
        info: dict[str, Any] = {}
        while not done:
            action = agent.act(obs, explore=False)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            steps += 1
            done = bool(terminated or truncated)
        success = bool(info.get("success", False))
        returns.append(total_reward)
        successes.append(success)
        lengths.append(steps)
        walls += int(bool(info.get("collision", info.get("wall_hit", False))))
        timeouts += int(bool(terminated is False and truncated is True))
        if record_curve:
            episode_rows.append(
                {
                    "episode": ep + 1,
                    "return": total_reward,
                    "success": int(success),
                    "steps": steps,
                }
            )
    n = max(len(returns), 1)
    n_success = sum(1 for s in successes if s)
    ci_low, ci_high = wilson_interval(n_success, len(returns)) if returns else (0.0, 0.0)
    summary = {
        "episodes": float(len(returns)),
        "success_rate": float(n_success / len(returns)) if returns else 0.0,
        "success_ci_low": float(ci_low),
        "success_ci_high": float(ci_high),
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "std_return": float(np.std(returns)) if returns else 0.0,
        "mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "mean_steps": float(np.mean(lengths)) if lengths else 0.0,
        "wall_rate": float(walls / n),
        "timeout_rate": float(timeouts / n),
    }
    if record_curve:
        summary["episodes_detail"] = episode_rows
    return summary


def write_json(data: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return p


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def plot_result_dir(result_dir: str | Path, out_name: str = "curve.png") -> Path:
    result_dir = Path(result_dir)
    summary_path = result_dir / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.csv not found in {result_dir}")
    with summary_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"summary.csv is empty: {summary_path}")
    fieldnames = set(rows[0].keys())
    x_key = "episode" if "episode" in fieldnames else ("step" if "step" in fieldnames else None)
    y_key = None
    for candidate in ("eval_success_rate", "success_rate", "return"):
        if candidate in fieldnames:
            y_key = candidate
            break
    if x_key is None or y_key is None:
        raise ValueError(f"summary.csv lacks plottable columns: {sorted(fieldnames)}")
    has_mode = "mode" in fieldnames
    groups: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        try:
            x = float(row[x_key])
            y = float(row[y_key])
        except (TypeError, ValueError):
            continue
        mode = row.get("mode", "run") if has_mode else "run"
        seed = row.get("seed", "0")
        groups[(mode, seed)].append((x, y))

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    for (mode, seed), points in sorted(groups.items()):
        points.sort(key=lambda p: p[0])
        label = f"{mode} seed {seed}" if has_mode else f"seed {seed}"
        ax.plot([p[0] for p in points], [p[1] for p in points], label=label, linewidth=1.4)
    modes = sorted({k[0] for k in groups}) if has_mode else ["run"]
    for mode in modes:
        seed_series = [
            sorted(points, key=lambda p: p[0])
            for (m, _), points in groups.items()
            if m == mode
        ]
        if len(seed_series) <= 1:
            continue
        x_common = [p[0] for p in seed_series[0]]
        y_mean = []
        for idx in range(len(x_common)):
            ys = [s[idx][1] for s in seed_series if idx < len(s)]
            y_mean.append(sum(ys) / len(ys))
        ax.plot(x_common, y_mean, label=f"{mode} mean", linewidth=2.2, linestyle="--")
    ax.set_xlabel(x_key)
    ax.set_ylabel(y_key)
    ax.set_title(f"{result_dir.name}: {y_key} vs {x_key}")
    ax.grid(True, alpha=0.3)
    if groups:
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = result_dir / out_name
    fig.savefig(out)
    plt.close(fig)
    return out
