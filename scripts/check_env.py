"""Environment self-check using Gymnasium's check_env."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gymnasium.utils.env_checker import check_env

from racetrack_rl.envs.race_env import RaceEnv
from racetrack_rl.envs.rewards import RewardConfig, RewardFunction
from racetrack_rl.envs.track import get_track


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-id", default="straight")
    parser.add_argument("--action-mode", default="discrete5", choices=["discrete5", "continuous"])
    parser.add_argument("--max-steps", type=int, default=200)
    args = parser.parse_args()
    track = get_track(args.track_id)
    env = RaceEnv(
        track=track,
        reward_fn=RewardFunction(RewardConfig(shaping_beta=1.0)),
        action_mode=args.action_mode,
        max_steps=args.max_steps,
    )
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=0)
    report = {
        "status": "ok",
        "track_id": args.track_id,
        "action_mode": args.action_mode,
        "observation_shape": list(obs.shape),
        "observation_dtype": str(obs.dtype),
        "action_space": str(env.action_space),
        "obs_min": float(obs.min()),
        "obs_max": float(obs.max()),
        "info_keys": sorted(info.keys()),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
