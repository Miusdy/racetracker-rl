"""Train DQN on the race environment, optionally with a curriculum."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import (  # noqa: E402
    build_env,
    evaluate_policy,
    load_config,
    plot_result_dir,
    save_config,
    write_json,
)
from racetrack_rl.agents.dqn import DQNAgent, DQNConfig  # noqa: E402
from racetrack_rl.agents.replay_buffer import Transition  # noqa: E402
from racetrack_rl.curriculum import CurriculumConfig, CurriculumManager  # noqa: E402
from racetrack_rl.utils.seed import seed_everything as set_seed  # noqa: E402


def _dqn_config_from_dict(agent_cfg: dict[str, Any], reward_cfg: dict[str, Any]) -> DQNConfig:
    """Map experiment agent config keys to the team DQNConfig schema."""
    return DQNConfig(
        gamma=float(agent_cfg.get("gamma", reward_cfg.get("gamma", 0.99))),
        learning_rate=float(agent_cfg.get("lr", agent_cfg.get("learning_rate", 3e-4))),
        batch_size=int(agent_cfg.get("batch_size", 64)),
        capacity=int(agent_cfg.get("buffer_capacity", agent_cfg.get("capacity", 100000))),
        target_interval=int(agent_cfg.get("target_update_interval", agent_cfg.get("target_interval", 1000))),
        epsilon_start=float(agent_cfg.get("epsilon_start", 1.0)),
        epsilon_end=float(agent_cfg.get("epsilon_end", 0.05)),
        epsilon_decay_steps=int(agent_cfg.get("epsilon_decay_steps", 20000)),
        warmup=int(agent_cfg.get("warmup_steps", agent_cfg.get("warmup", 1000))),
        hidden=tuple(int(h) for h in agent_cfg.get("hidden_sizes", agent_cfg.get("hidden", (128, 128)))),
        double_dqn=bool(agent_cfg.get("double_dqn", True)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg["seed"])
    set_seed(seed)
    env_cfg = dict(cfg.get("env", {}))
    agent_cfg = dict(cfg.get("agent", {}))
    train_cfg = dict(cfg.get("training", {}))
    curriculum_cfg = dict(cfg.get("curriculum", {}))
    curriculum_enabled = bool(curriculum_cfg.get("enabled", False))
    mode = str(cfg.get("mode", "curriculum" if curriculum_enabled else "direct"))
    base_track = str(env_cfg.get("track_id", "hard"))

    env = build_env(cfg)
    dqn_cfg = _dqn_config_from_dict(agent_cfg, dict(cfg.get("reward", {})))
    agent = DQNAgent(
        int(env.observation_space.shape[0]),
        int(env.action_space.n),
        config=dqn_cfg,
        seed=seed,
    )

    manager: CurriculumManager | None = None
    if curriculum_enabled:
        curr_keys = {k: v for k, v in curriculum_cfg.items() if k != "enabled"}
        manager = CurriculumManager(CurriculumConfig.from_dict(curr_keys))

    total_steps = int(train_cfg.get("total_steps", 80000))
    eval_interval_steps = int(train_cfg.get("eval_interval_steps", 4000))
    eval_episodes = int(train_cfg.get("eval_episodes", 20))
    final_eval_episodes = int(train_cfg.get("final_eval_episodes", 100))
    train_randomize = bool(env_cfg.get("randomize_start", True))

    eval_envs: dict[str, Any] = {}

    def get_eval_env(track_id: str) -> Any:
        if track_id not in eval_envs:
            eval_envs[track_id] = build_env(
                cfg, track_id=track_id, reward_override={"shaping_beta": 0.0}
            )
        return eval_envs[track_id]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    final_checkpoint = checkpoint_dir / f"{mode}_seed_{seed}.pt"
    best_checkpoint = checkpoint_dir / f"{mode}_seed_{seed}_best.pt"

    log_path = output_dir / "train_log.csv"
    log_fields = [
        "episode",
        "step",
        "return",
        "success",
        "epsilon",
        "loss",
        "eval_success_rate",
        "track_id",
        "seed",
        "q_mean",
        "target_syncs",
    ]
    log_fh = log_path.open("w", newline="", encoding="utf-8")
    logger = csv.DictWriter(log_fh, fieldnames=log_fields)
    logger.writeheader()

    curve_rows: list[dict[str, Any]] = []
    stage_durations: list[dict[str, Any]] = []
    stage_start_step = 0
    stage_episodes = 0
    best_score = (-1.0, -1e18)
    last_eval_success = 0.0
    next_eval_step = eval_interval_steps

    # Initial evaluation at step 0 for a complete learning curve.
    initial_track = manager.current_track_id if manager else base_track
    init_stats = evaluate_policy(
        agent,
        get_eval_env(initial_track),
        episodes=eval_episodes,
        seed=seed * 100000,
        randomize_start=True,
    )
    last_eval_success = float(init_stats["success_rate"])
    curve_rows.append(
        {
            "mode": mode,
            "seed": seed,
            "episode": 0,
            "step": 0,
            "eval_success_rate": round(last_eval_success, 4),
            "mean_return": round(float(init_stats["mean_return"]), 4),
            "wall_rate": round(float(init_stats["wall_rate"]), 4),
            "timeout_rate": round(float(init_stats["timeout_rate"]), 4),
            "track_id": initial_track,
        }
    )

    episode = 0
    last_loss = 0.0
    last_q_mean = 0.0
    while agent.steps < total_steps:
        episode += 1
        track_id = manager.current_track_id if manager else base_track
        stage_episodes += 1
        obs, _ = env.reset(
            seed=seed * 1000000 + episode,
            options={"track_id": track_id, "randomize_start": train_randomize},
        )
        done = False
        ep_return = 0.0
        info: dict[str, Any] = {}
        while not done and agent.steps < total_steps:
            action = agent.act(obs, explore=True)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.observe(Transition(obs, action, reward, next_obs, terminated, truncated))
            stats = agent.update()
            if stats is not None:
                last_loss = float(stats["loss"])
                last_q_mean = float(stats.get("q_mean", 0.0))
            obs = next_obs
            ep_return += float(reward)
            done = bool(terminated or truncated)

            if agent.steps >= next_eval_step and agent.steps < total_steps:
                eval_track = manager.current_track_id if manager else base_track
                eval_stats = evaluate_policy(
                    agent,
                    get_eval_env(eval_track),
                    episodes=eval_episodes,
                    seed=seed * 100000 + agent.steps,
                    randomize_start=True,
                )
                last_eval_success = float(eval_stats["success_rate"])
                curve_rows.append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "episode": episode,
                        "step": agent.steps,
                        "eval_success_rate": round(last_eval_success, 4),
                        "mean_return": round(float(eval_stats["mean_return"]), 4),
                        "wall_rate": round(float(eval_stats["wall_rate"]), 4),
                        "timeout_rate": round(float(eval_stats["timeout_rate"]), 4),
                        "track_id": eval_track,
                    }
                )
                score = (last_eval_success, float(eval_stats["mean_return"]))
                if score > best_score:
                    best_score = score
                    agent.save(best_checkpoint)
                if manager is not None:
                    promoted = manager.update(
                        {"success_rate": last_eval_success, "episodes": eval_episodes}
                    )
                    if promoted:
                        stage_durations.append(
                            {
                                "stage": eval_track,
                                "start_step": stage_start_step,
                                "end_step": agent.steps,
                                "steps": agent.steps - stage_start_step,
                                "episodes": stage_episodes,
                            }
                        )
                        print(
                            f"[curriculum] seed={seed} step={agent.steps} "
                            f"promoted {eval_track} -> {manager.current_track_id}"
                        )
                        stage_start_step = agent.steps
                        stage_episodes = 0
                next_eval_step += eval_interval_steps

        logger.writerow(
            {
                "episode": episode,
                "step": agent.steps,
                "return": round(ep_return, 4),
                "success": int(bool(info.get("success", False))),
                "epsilon": round(agent.epsilon, 5),
                "loss": round(last_loss, 6),
                "eval_success_rate": round(last_eval_success, 4),
                "track_id": track_id,
                "seed": seed,
                "q_mean": round(last_q_mean, 6),
                "target_syncs": agent.target_syncs,
            }
        )
    log_fh.close()
    agent.save(final_checkpoint)
    if manager is not None:
        stage_durations.append(
            {
                "stage": manager.current_stage,
                "start_step": stage_start_step,
                "end_step": agent.steps,
                "steps": agent.steps - stage_start_step,
                "episodes": stage_episodes,
                "completed": False,
            }
        )

    trained_steps = int(agent.steps)
    if best_checkpoint.exists():
        agent.load(best_checkpoint)
    final_stats = evaluate_policy(
        agent,
        get_eval_env(base_track),
        episodes=final_eval_episodes,
        seed=seed * 7919 + 17,
        randomize_start=True,
    )

    first_success_step = None
    for row in curve_rows:
        if str(row.get("track_id", base_track)) == base_track and float(row["eval_success_rate"]) >= 0.8:
            first_success_step = int(row["step"])
            break
    final_stats.update(
        {
            "mode": mode,
            "seed": seed,
            "total_steps": trained_steps,
            "best_eval_success_rate": float(best_score[0]),
            "steps_to_80": first_success_step,
            "stage_durations": stage_durations,
            "curriculum_history": manager.history if manager is not None else [],
            "curve": curve_rows,
        }
    )
    save_config(cfg, output_dir / "config.yaml")
    write_json(final_stats, output_dir / "eval.json")

    summary_path = output_dir / "summary.csv"
    summary_fields = [
        "mode",
        "seed",
        "episode",
        "step",
        "eval_success_rate",
        "mean_return",
        "wall_rate",
        "timeout_rate",
        "track_id",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        for row in curve_rows:
            writer.writerow(row)
    try:
        plot_result_dir(output_dir)
    except Exception as exc:  # pragma: no cover
        print(f"warning: plotting failed: {exc}")
    print(
        f"[train] mode={mode} seed={seed} success={final_stats['success_rate']:.3f} "
        f"return={final_stats['mean_return']:.2f} steps={final_stats['total_steps']}"
    )


if __name__ == "__main__":
    main()
