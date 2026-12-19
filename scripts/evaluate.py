"""Evaluate a trained tabular-Q or DQN checkpoint on a fixed evaluation protocol."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import build_env, evaluate_policy, write_json  # noqa: E402
from racetrack_rl.agents.dqn import DQNAgent, DQNConfig  # noqa: E402
from racetrack_rl.agents.tabular_q import StateDiscretizer, TabularQAgent, TabularQConfig  # noqa: E402
from racetrack_rl.utils.config import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--track-id", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    env_cfg = cfg.get("env", {})
    agent_cfg = cfg.get("agent", {})
    env = build_env(
        cfg,
        track_id=args.track_id,
        reward_override={"shaping_beta": 0.0},
    )
    agent_type = agent_cfg.get("type", "dqn")
    if agent_type == "tabular_q":
        disc_cfg = dict(agent_cfg.get("discretizer", {}))
        disc = StateDiscretizer(
            n_rays_total=env.n_rays,
            ray_indices=tuple(disc_cfg.get("ray_indices", (2, 3, 4))),
            ray_bins=int(disc_cfg.get("ray_bins", 4)),
            speed_bins=int(disc_cfg.get("speed_bins", 4)),
            heading_bins=int(disc_cfg.get("heading_bins", 5)),
            distance_bins=int(disc_cfg.get("distance_bins", 5)),
        )
        q_cfg = TabularQConfig.from_dict(agent_cfg)
        agent = TabularQAgent(
            n_states=disc.n_states,
            n_actions=int(env.action_space.n),
            config=q_cfg,
            discretizer=disc,
            seed=args.seed,
        )
    else:
        dqn_cfg = DQNConfig.from_dict(agent_cfg)
        dqn_cfg.obs_dim = int(env.observation_space.shape[0])
        dqn_cfg.n_actions = int(env.action_space.n)
        agent = DQNAgent(config=dqn_cfg, seed=args.seed)
    agent.load(args.checkpoint)
    result = evaluate_policy(
        agent,
        env,
        episodes=args.episodes,
        seed=args.seed,
        randomize_start=True,
    )
    result.update(
        {
            "checkpoint": str(args.checkpoint),
            "agent_type": agent_type,
            "track_id": env.track.name,
            "episodes": args.episodes,
            "seed": args.seed,
        }
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        write_json(result, args.output)


if __name__ == "__main__":
    main()
