"""Train continuous-action PPO (P1) on a Gymnasium or RaceEnv task."""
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

from common import build_env, evaluate_policy, mean_std, write_json, load_config, save_config, plot_result_dir  # noqa: E402
from racetrack_rl.agents.ppo import PPOAgent, PPOConfig  # noqa: E402
from racetrack_rl.utils.seed import seed_everything as set_seed  # noqa: E402


def _make_env(cfg: dict[str, Any]) -> tuple[Any, str, Any]:
    env_cfg = dict(cfg.get("env", {}))
    env_type = str(env_cfg.get("type", "pendulum"))
    if env_type == "pendulum":
        import gymnasium as gym

        env = gym.make("Pendulum-v1")
        return env, "pendulum", env.action_space
    env = build_env(cfg, action_mode="continuous")
    return env, "race", env.action_space


def _eval_pendulum(agent: PPOAgent, env: Any, episodes: int, seed: int) -> dict[str, Any]:
    returns: list[float] = []
    lengths: list[int] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed * 100003 + ep)
        done = False
        total = 0.0
        steps = 0
        while not done:
            action = agent.act(obs, explore=False)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            steps += 1
            done = bool(terminated or truncated)
        returns.append(total)
        lengths.append(steps)
    return {
        "episodes": episodes,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_steps": float(np.mean(lengths)),
        "success_rate": float(np.mean([r > -200.0 for r in returns])),
    }


def train_single_seed(
    cfg: dict[str, Any], seed: int, output_dir: Path, checkpoint_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    set_seed(seed)
    env, env_type, action_space = _make_env(cfg)
    eval_env, _, _ = _make_env(cfg)
    obs_dim = int(np.prod(env.observation_space.shape))
    act_dim = int(np.prod(action_space.shape))
    agent_cfg = dict(cfg.get("agent", {}))
    agent_cfg["obs_dim"] = obs_dim
    agent_cfg["act_dim"] = act_dim
    agent_cfg["seed"] = seed
    ppo_cfg = PPOConfig.from_dict(agent_cfg)
    ppo_cfg.obs_dim = obs_dim
    ppo_cfg.act_dim = act_dim
    ppo_cfg.seed = seed
    agent = PPOAgent(config=ppo_cfg, seed=seed)

    train_cfg = dict(cfg.get("training", {}))
    total_steps = int(train_cfg.get("total_steps", 20000))
    eval_interval = int(train_cfg.get("eval_interval_steps", 5000))
    eval_episodes = int(train_cfg.get("eval_episodes", 5))
    final_eval_episodes = int(train_cfg.get("final_eval_episodes", 10))
    n_steps = int(ppo_cfg.n_steps)

    eval_fn = (
        (lambda a, e, n, s: _eval_pendulum(a, e, n, s))
        if env_type == "pendulum"
        else (lambda a, e, n, s: evaluate_policy(a, e, n, seed=s, randomize_start=True))
    )

    log_path = output_dir / "logs" / f"seed_{seed}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fields = [
        "step",
        "return",
        "success",
        "actor_loss",
        "value_loss",
        "entropy",
        "eval_success_rate",
        "seed",
    ]
    log_fh = log_path.open("w", newline="", encoding="utf-8")
    logger = csv.DictWriter(log_fh, fieldnames=log_fields)
    logger.writeheader()

    curve_rows: list[dict[str, Any]] = []
    if env_type == "race":
        obs, _ = env.reset(seed=seed * 100000, options={"track_id": cfg["env"].get("track_id", "medium"), "randomize_start": True})
    else:
        obs, _ = env.reset(seed=seed * 100000)
    episode_return = 0.0
    episode_steps = 0
    total_steps_done = 0
    next_eval = eval_interval
    stats: dict[str, float] = {}
    best_score = (-1e18, -1e18)
    best_checkpoint = checkpoint_dir / f"ppo_seed_{seed}_best.pt"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    while total_steps_done < total_steps:
        for _ in range(n_steps):
            action = agent.act(obs, explore=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.observe(
                {
                    "obs": obs,
                    "reward": reward,
                    "next_obs": next_obs,
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )
            episode_return += float(reward)
            episode_steps += 1
            total_steps_done += 1
            obs = next_obs
            if terminated or truncated:
                logger.writerow(
                    {
                        "step": total_steps_done,
                        "return": round(episode_return, 4),
                        "success": int(bool(info.get("success", False))),
                        "actor_loss": round(stats.get("actor_loss", 0.0), 6),
                        "value_loss": round(stats.get("value_loss", 0.0), 6),
                        "entropy": round(stats.get("entropy", 0.0), 6),
                        "eval_success_rate": round(curve_rows[-1]["eval_success_rate"], 4) if curve_rows else 0.0,
                        "seed": seed,
                    }
                )
                episode_return = 0.0
                episode_steps = 0
                if env_type == "race":
                    obs, _ = env.reset(
                        seed=seed * 100000 + total_steps_done,
                        options={
                            "track_id": cfg["env"].get("track_id", "medium"),
                            "randomize_start": True,
                        },
                    )
                else:
                    obs, _ = env.reset(seed=seed * 100000 + total_steps_done)
            if total_steps_done >= total_steps:
                break
        result = agent.update()
        if result is not None:
            stats = result
        if total_steps_done >= next_eval or total_steps_done >= total_steps:
            ev = eval_fn(agent, eval_env, eval_episodes, seed * 1000 + total_steps_done)
            curve_rows.append(
                {
                    "seed": seed,
                    "step": total_steps_done,
                    "eval_success_rate": round(float(ev["success_rate"]), 4),
                    "mean_return": round(float(ev["mean_return"]), 4),
                }
            )
            score = (float(ev["mean_return"]), float(ev["success_rate"]))
            if score > best_score:
                best_score = score
                agent.save(best_checkpoint)
            next_eval += eval_interval
    log_fh.close()
    agent.save(checkpoint_dir / f"ppo_seed_{seed}.pt")
    if best_checkpoint.exists():
        agent.load(best_checkpoint)
    final_stats = eval_fn(agent, eval_env, final_eval_episodes, seed * 7919 + 17)
    final_stats.update(
        {
            "seed": seed,
            "total_steps": total_steps_done,
            "env_type": env_type,
            "update_count": agent.update_count,
        }
    )
    env.close()
    eval_env.close()
    return final_stats, curve_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint-dir", default="checkpoints/ppo")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds or ([args.seed] if args.seed is not None else [int(cfg["seed"])])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir)
    all_metrics: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    for seed in seeds:
        metrics, rows = train_single_seed(cfg, int(seed), output_dir, checkpoint_dir)
        all_metrics.append(metrics)
        all_rows.extend(rows)
        print(
            f"[ppo] seed={seed} return={metrics['mean_return']:.2f} "
            f"success={metrics['success_rate']:.3f} steps={metrics['total_steps']}"
        )
    save_config(cfg, output_dir / "config.yaml")
    summary_fields = ["seed", "step", "eval_success_rate", "mean_return"]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        for row in sorted(all_rows, key=lambda r: (r["seed"], r["step"])):
            writer.writerow(row)
    eval_payload = {
        "experiment": "E6_ppo_continuous",
        "seeds": [int(s) for s in seeds],
        "per_seed": all_metrics,
        "aggregate": {
            "success_rate_mean": mean_std([float(m["success_rate"]) for m in all_metrics])[0],
            "mean_return_mean": mean_std([float(m["mean_return"]) for m in all_metrics])[0],
        },
    }
    write_json(eval_payload, output_dir / "eval.json")
    try:
        plot_result_dir(output_dir)
    except Exception as exc:  # pragma: no cover
        print(f"warning: plotting failed: {exc}")


if __name__ == "__main__":
    main()
