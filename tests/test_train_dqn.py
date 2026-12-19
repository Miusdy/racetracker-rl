"""Exercise the training entry point and shared logging contract."""
import csv
import json

import numpy as np

from scripts.train import evaluate, make_cartpole_env, train


def test_cartpole_training(tmp_path):
    config = {"seed": 0, "reward": {}, "env": {},
              "agent": {"buffer_capacity": 128, "batch_size": 8, "warmup_steps": 8,
                        "hidden_sizes": [16, 16], "target_update_steps": 20}}
    train(config, seed=0, steps=200, output=tmp_path, env_factory=make_cartpole_env,
          eval_interval=100, eval_episodes=1)
    assert (tmp_path / "best.pt").exists()
    assert (tmp_path / "last.pt").exists()
    assert json.loads((tmp_path / "eval.json").read_text())["mean_return"] > 0
    with (tmp_path / "train.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert int(rows[-1]["step"]) == 200
    assert len((tmp_path / "train.jsonl").read_text().splitlines()) == len(rows)


def test_evaluation_uses_unshaped_reward():
    class Agent:
        def act(self, obs, explore=False):
            return 0

    class Env:
        def reset(self, seed=None):
            return np.zeros(2), {}

        def step(self, action):
            return np.zeros(2), 8.0, True, False, {
                "success": True, "reward_components": {"total": 8.0, "shaping": 3.0}}

    result = evaluate(Env(), Agent(), 2, 0)
    assert result == {"mean_return": 5.0, "success_rate": 1.0}

def test_shared_schema_config():
    from pathlib import Path

    import pytest

    from racetrack_rl.agents.dqn import DQNConfig
    from racetrack_rl.utils.config import ConfigError, load_config, resolve_config

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs/dqn/race.yaml")
    assert DQNConfig.from_schema(cfg["agent"]).learning_rate == cfg["agent"]["lr"]
    with pytest.raises(ConfigError):
        resolve_config({"seed": 0, "reward": {"beta": 1}, "env": {}, "agent": {}})
