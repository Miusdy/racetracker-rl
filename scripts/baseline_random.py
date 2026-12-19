"""Random policy baseline (E0) on a chosen track."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import build_env, write_json  # noqa: E402
from racetrack_rl.utils.config import load_config  # noqa: E402


class _RandomAgent:
    def __init__(self, n_actions: int, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.n_actions = n_actions

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        del obs, explore
        return int(self.rng.integers(self.n_actions))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/tabular.yaml")
    parser.add_argument("--track-id", default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    env = build_env(cfg, track_id=args.track_id, reward_override={"shaping_beta": 0.0})
    from common import evaluate_policy

    agent = _RandomAgent(int(env.action_space.n), args.seed)
    result = evaluate_policy(agent, env, args.episodes, seed=args.seed, randomize_start=True)
    result.update({"track_id": env.track.name, "episodes": args.episodes, "seed": args.seed})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        write_json(result, args.output)


if __name__ == "__main__":
    main()
