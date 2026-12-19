"""Train and evaluate the tabular Q-learning baseline (experiment E1)."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import build_env, evaluate_policy, mean_std, write_json  # noqa: E402
from plot_results import plot_result_dir  # noqa: E402
from racetrack_rl.agents.tabular_q import (  # noqa: E402
    StateDiscretizer,
    TabularQAgent,
    TabularQConfig,
    estimate_state_space_size,
)
from racetrack_rl.utils.config import load_config, save_config  # noqa: E402
from racetrack_rl.utils.seed import set_seed  # noqa: E402


def _discretizer_from_config(agent_cfg: dict[str, Any], n_rays_total: int) -> StateDiscretizer:
    disc_cfg = dict(agent_cfg.get("discretizer", {}))
    flat_keys = (
        "ray_indices",
        "ray_bins",
        "speed_bins",
        "heading_bins",
        "distance_bins",
    )
    for key in flat_keys:
        if key in agent_cfg and key not in disc_cfg:
            disc_cfg[key] = agent_cfg[key]
    return StateDiscretizer(
        n_rays_total=n_rays_total,
        ray_indices=tuple(disc_cfg.get("ray_indices", (2, 3, 4))),
        ray_bins=int(disc_cfg.get("ray_bins", 4)),
        speed_bins=int(disc_cfg.get("speed_bins", 4)),
        heading_bins=int(disc_cfg.get("heading_bins", 5)),
        distance_bins=int(disc_cfg.get("distance_bins", 5)),
    )


def train_single_seed(
    cfg: dict[str, Any],
    seed: int,
    output_dir: Path,
    checkpoint_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    set_seed(seed)
    env_cfg = dict(cfg.get("env", {}))
    agent_cfg = dict(cfg.get("agent", {}))
    train_cfg = dict(cfg.get("training", {}))
    track_id = env_cfg.get("track_id", "medium")
    randomize_start = bool(env_cfg.get("randomize_start", True))

    env = build_env(cfg)
    discretizer = _discretizer_from_config(agent_cfg, env.n_rays)
    q_cfg = TabularQConfig.from_dict(agent_cfg)
    q_cfg.seed = seed
    if "gamma" not in agent_cfg:
        q_cfg.gamma = float(cfg.get("reward", {}).get("gamma", q_cfg.gamma))
    agent = TabularQAgent(
        n_states=discretizer.n_states,
        n_actions=int(env.action_space.n),
        config=q_cfg,
        discretizer=discretizer,
        seed=seed,
    )
    # Fixed evaluation reward: shaping disabled for fair comparisons.
    eval_env = build_env(cfg, reward_override={"shaping_beta": 0.0})

    episodes = int(train_cfg.get("episodes", 2000))
    eval_interval = int(train_cfg.get("eval_interval_episodes", 50))
    eval_episodes = int(train_cfg.get("eval_episodes", 20))
    final_eval_episodes = int(train_cfg.get("final_eval_episodes", 100))

    log_path = output_dir / "logs" / f"seed_{seed}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "episode",
        "step",
        "return",
        "success",
        "epsilon",
        "td_error",
        "eval_success_rate",
        "track_id",
        "seed",
        "state_space_size",
    ]
    log_fh = log_path.open("w", newline="", encoding="utf-8")
    logger = csv.DictWriter(log_fh, fieldnames=fieldnames)
    logger.writeheader()

    curve_rows: list[dict[str, Any]] = []
    best_score = (-1.0, -1e18)
    best_checkpoint = checkpoint_dir / f"seed_{seed}.npz"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    last_eval_success = 0.0
    global_step = 0
    recent_td: list[float] = []

    for episode in range(1, episodes + 1):
        obs, _ = env.reset(
            seed=seed * 100000 + episode,
            options={"randomize_start": randomize_start},
        )
        done = False
        ep_return = 0.0
        ep_steps = 0
        info: dict[str, Any] = {}
        while not done:
            action = agent.act(obs, explore=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            td_error = agent.observe((obs, action, reward, next_obs, terminated, truncated))
            recent_td.append(float(td_error))
            global_step += 1
            agent.decay_epsilon(global_step)
            obs = next_obs
            ep_return += float(reward)
            ep_steps += 1
            done = bool(terminated or truncated)
        logger.writerow(
            {
                "episode": episode,
                "step": global_step,
                "return": round(ep_return, 4),
                "success": int(bool(info.get("success", False))),
                "epsilon": round(agent.epsilon, 5),
                "td_error": round(float(np.mean(recent_td[-ep_steps:])) if recent_td else 0.0, 6),
                "eval_success_rate": round(last_eval_success, 4),
                "track_id": track_id,
                "seed": seed,
                "state_space_size": discretizer.n_states,
            }
        )
        if episode % eval_interval == 0 or episode == episodes:
            eval_stats = evaluate_policy(
                agent,
                eval_env,
                episodes=eval_episodes,
                seed=seed * 1000 + episode,
                randomize_start=True,
            )
            last_eval_success = float(eval_stats["success_rate"])
            curve_rows.append(
                {
                    "seed": seed,
                    "episode": episode,
                    "step": global_step,
                    "eval_success_rate": round(last_eval_success, 4),
                    "mean_return": round(float(eval_stats["mean_return"]), 4),
                    "wall_rate": round(float(eval_stats["wall_rate"]), 4),
                    "timeout_rate": round(float(eval_stats["timeout_rate"]), 4),
                }
            )
            score = (last_eval_success, float(eval_stats["mean_return"]))
            if score > best_score:
                best_score = score
                agent.save(best_checkpoint)
    log_fh.close()

    if best_checkpoint.exists():
        agent.load(best_checkpoint)
    final_stats = evaluate_policy(
        agent,
        eval_env,
        episodes=final_eval_episodes,
        seed=seed * 7919 + 17,
        randomize_start=True,
    )
    final_stats["seed"] = seed
    final_stats["best_eval_success_rate"] = best_score[0]
    final_stats["total_steps"] = global_step
    final_stats["state_space_size"] = discretizer.n_states
    return final_stats, curve_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default="checkpoints/tabular_ql")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds or ([args.seed] if args.seed is not None else [int(cfg["seed"])])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir)

    all_metrics: list[dict[str, Any]] = []
    all_curve_rows: list[dict[str, Any]] = []
    for seed in seeds:
        metrics, curve_rows = train_single_seed(cfg, int(seed), output_dir, checkpoint_dir)
        all_metrics.append(metrics)
        all_curve_rows.extend(curve_rows)
        print(
            f"[tabular_q] seed={seed} success={metrics['success_rate']:.3f} "
            f"return={metrics['mean_return']:.2f} steps={metrics['total_steps']}"
        )

    save_config(cfg, output_dir / "config.yaml")
    summary_path = output_dir / "summary.csv"
    summary_fields = [
        "seed",
        "episode",
        "step",
        "eval_success_rate",
        "mean_return",
        "wall_rate",
        "timeout_rate",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        for row in sorted(all_curve_rows, key=lambda r: (r["seed"], r["episode"])):
            writer.writerow(row)

    env_cfg = cfg.get("env", {})
    agent_cfg = cfg.get("agent", {})
    tabular_disc = _discretizer_from_config(
        agent_cfg, n_rays_total=7
    )
    success_values = [float(m["success_rate"]) for m in all_metrics]
    mean_s, std_s = mean_std(success_values)
    eval_payload = {
        "experiment": "E1_tabular_ql",
        "seeds": [int(s) for s in seeds],
        "per_seed": all_metrics,
        "aggregate": {
            "success_rate_mean": mean_s,
            "success_rate_std": std_s,
            "mean_return_mean": mean_std([float(m["mean_return"]) for m in all_metrics])[0],
        },
        "state_space": {
            "tabular_states": tabular_disc.n_states,
            "tabular_config": tabular_disc.to_dict(),
            "full_7ray_5bin_states": estimate_state_space_size(
                n_rays=7, ray_bins=5, speed_bins=4, heading_bins=5, distance_bins=5
            ),
            "full_7ray_5bin_config": {
                "n_rays": 7,
                "ray_bins": 5,
                "speed_bins": 4,
                "heading_bins": 5,
                "distance_bins": 5,
            },
        },
        "env": env_cfg,
    }
    write_json(eval_payload, output_dir / "eval.json")
    try:
        out = plot_result_dir(output_dir)
        print(f"wrote {out}")
    except Exception as exc:  # pragma: no cover
        print(f"warning: plotting failed: {exc}")


if __name__ == "__main__":
    main()
