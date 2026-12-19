"""Train a discrete DQN with shared configuration and logging."""
from __future__ import annotations

import argparse
import importlib
import json
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import yaml

from racetrack_rl.agents.dqn import DQNAgent, DQNConfig
from racetrack_rl.agents.replay_buffer import Transition
from racetrack_rl.utils.config import load_config, resolve_config
from racetrack_rl.utils.logger import MetricsLogger, TRAIN_LOG_FIELDS
from racetrack_rl.utils.seed import seed_everything


def resolve(spec: str):
    """Resolve a callable using the evaluation script's module:attribute convention."""
    module, symbol = spec.split(":", 1)
    obj = importlib.import_module(module)
    for part in symbol.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise ValueError(f"Not a callable factory: {spec}")
    return obj


def make_env(*, seed: int, config: dict | None = None, evaluation: bool = False):
    """Build a race environment. Evaluation always disables shaping."""
    cfg = config or resolve_config({"seed": seed, "reward": {}, "env": {}, "agent": {}})
    reward = dict(cfg["reward"])
    if evaluation or config is None:
        reward["shaping_beta"] = 0.0
    env_cfg = cfg["env"]
    reward_config = resolve("racetrack_rl.envs.rewards:RewardConfig")(**reward)
    reward_fn = resolve("racetrack_rl.envs.rewards:RewardFunction")(reward_config)
    env = resolve("racetrack_rl.envs.race_env:RaceEnv")(
        reward_fn=reward_fn, track_id=env_cfg["track_id"], action_mode=env_cfg["action_mode"],
        max_steps=env_cfg["max_steps"], render_mode=env_cfg["render_mode"],
        ray_angles_deg=np.linspace(-90, 90, env_cfg["n_rays"]),
    )
    env.action_space.seed(seed)
    return env


def make_cartpole_env(*, seed: int):
    """Provide a Gymnasium smoke-test factory with the same seed signature."""
    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)
    return env


def evaluate(env, agent: DQNAgent, episodes: int, seed: int) -> dict:
    """Use the same unshaped return convention as scripts/evaluate.py."""
    from scripts.evaluate import episode_success, unshaped_reward

    if episodes < 1:
        raise ValueError("episodes must be positive")
    returns, successes = [], []
    for i in range(episodes):
        obs, info = env.reset(seed=seed + i)
        total = 0.0
        while True:
            obs, reward, terminated, truncated, info = env.step(agent.act(obs, explore=False))
            total += unshaped_reward(reward, info)
            if terminated or truncated:
                break
        returns.append(total)
        if any(key in info for key in ("success", "reached_goal", "is_goal", "outcome")):
            successes.append(float(episode_success(info, terminated, truncated)))
    result = {"mean_return": sum(returns) / episodes}
    if successes:
        result["success_rate"] = sum(successes) / len(successes)
    return result


def train(config: dict, seed: int, steps: int, output: Path, *,
          env_factory=None, curriculum=None, eval_interval: int = 10_000,
          eval_episodes: int = 20, resume: str | None = None) -> None:
    cfg = resolve_config({**config, "seed": seed})
    if min(steps, eval_interval, eval_episodes) < 1:
        raise ValueError("steps and evaluation settings must be positive")
    seed_everything(seed)
    if env_factory is None:
        train_factory = partial(make_env, config=cfg)
        eval_factory = partial(make_env, config=cfg, evaluation=True)
    else:
        # Both factories follow the evaluate.py contract: factory(seed=...).
        train_factory = eval_factory = env_factory
    env = train_factory(seed=seed)
    eval_env = None
    try:
        eval_env = eval_factory(seed=seed + 100_000)
        if not isinstance(env.action_space, gym.spaces.Discrete) or len(env.observation_space.shape) != 1:
            raise ValueError("DQN requires vector observations and discrete actions")
        agent = DQNAgent(env.observation_space.shape[0], env.action_space.n,
                         DQNConfig.from_schema(cfg["agent"]), seed=seed)
        if resume:
            agent.load(resume)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        eval_stats = {}

        def reset(episode: int):
            options = {"track_id": curriculum.select(episode, eval_stats)} if curriculum else None
            return env.reset(seed=seed if episode == 0 else None, options=options)[0]

        obs = reset(0)
        episode, total = 0, 0.0
        metrics = {}
        best = float("-inf")
        with MetricsLogger(output, fieldnames=TRAIN_LOG_FIELDS, filename="train") as logger:
            for step in range(1, steps + 1):
                action = agent.act(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                agent.observe(Transition(obs, action, reward, next_obs, terminated, truncated))
                update = agent.update()
                if update is not None:
                    metrics = update
                total += reward
                obs = next_obs
                done = terminated or truncated
                eval_now = step % eval_interval == 0 or step == steps
                if eval_now:
                    eval_stats = evaluate(eval_env, agent, eval_episodes, seed + 100_000)
                    if curriculum:
                        curriculum.update(eval_stats)
                    score = eval_stats.get("success_rate", eval_stats["mean_return"])
                    if score > best:
                        best = score
                        agent.save(output / "best.pt")
                    (output / "eval.json").write_text(json.dumps(eval_stats, indent=2), encoding="utf-8")
                if done or eval_now:
                    logger.log({"episode": episode, "step": agent.steps, "return": total,
                                "success": info.get("success", "") if done else "",
                                "epsilon": agent.epsilon, **metrics,
                                "eval_success_rate": eval_stats.get("success_rate", "") if eval_now else "",
                                "track_id": info.get("track_id", ""), "seed": seed})
                if done:
                    episode += 1
                    total = 0.0
                    if step < steps:
                        obs = reset(episode)
        agent.save(output / "last.pt")
    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--output", type=Path, default=Path("runs/dqn"))
    parser.add_argument("--env-spec", help="Optional factory with signature factory(seed=...)")
    parser.add_argument("--curriculum-spec", help="Optional factory accepting the validated config")
    parser.add_argument("--eval-interval", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--resume", help="Checkpoint to restore")
    args = parser.parse_args()
    config = load_config(args.config)
    curriculum = resolve(args.curriculum_spec)(config) if args.curriculum_spec else None
    train(config, config["seed"] if args.seed is None else args.seed, args.steps, args.output,
          env_factory=resolve(args.env_spec) if args.env_spec else None, curriculum=curriculum,
          eval_interval=args.eval_interval, eval_episodes=args.eval_episodes, resume=args.resume)


if __name__ == "__main__":
    main()
