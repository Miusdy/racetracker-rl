"""Shared helpers for training and evaluation scripts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from racetrack_rl.envs.race_env import RaceEnv
from racetrack_rl.envs.rewards import RewardConfig, RewardFunction
from racetrack_rl.envs.track import DEFAULT_TRACK_WIDTH, get_track
from racetrack_rl.utils.metrics import summarize_episodes


def build_env(
    cfg: dict[str, Any],
    track_id: str | None = None,
    reward_override: dict[str, Any] | None = None,
    action_mode: str | None = None,
    max_steps: int | None = None,
) -> RaceEnv:
    env_cfg = dict(cfg.get("env", {}))
    tid = track_id or env_cfg.get("track_id", "straight")
    width = float(env_cfg.get("track_width", DEFAULT_TRACK_WIDTH))
    track = get_track(tid, width=width)
    reward_dict = dict(cfg.get("reward", {}))
    if reward_override:
        reward_dict.update(reward_override)
    reward_cfg = RewardConfig.from_dict(reward_dict)
    reward_fn = RewardFunction(reward_cfg)
    mode = action_mode or env_cfg.get("action_mode", "discrete5")
    steps = int(max_steps or env_cfg.get("max_steps", 500))
    return RaceEnv(
        track=track,
        reward_fn=reward_fn,
        action_mode=mode,
        render_mode=None,
        max_steps=steps,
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
        obs, _ = env.reset(
            seed=int(seed) * 100003 + ep,
            options={"randomize_start": randomize_start},
        )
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
        walls += int(bool(info.get("wall_hit", False)))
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
    summary = summarize_episodes(returns, successes, lengths)
    summary["wall_rate"] = float(walls / episodes) if episodes else 0.0
    summary["timeout_rate"] = float(timeouts / episodes) if episodes else 0.0
    summary["mean_steps"] = float(np.mean(lengths)) if lengths else 0.0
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
