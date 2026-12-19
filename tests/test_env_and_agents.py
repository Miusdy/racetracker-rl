"""Environment, reward and DQN integration sanity tests (canonical team modules)."""
import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from racetrack_rl.agents.dqn import DQNAgent, DQNConfig, td_targets
from racetrack_rl.agents.replay_buffer import ReplayBuffer, Transition
from racetrack_rl.envs.race_env import RaceEnv
from racetrack_rl.envs.rewards import RewardConfig, RewardFunction
from racetrack_rl.envs.track import make_track


def _make_env(track_id="straight", beta=1.0, max_steps=300):
    return RaceEnv(
        track=make_track(track_id),
        reward_fn=RewardFunction(RewardConfig(shaping_beta=beta)),
        max_steps=max_steps,
    )


def test_track_geometry_and_rays():
    track = make_track("medium")
    assert track.length > 20
    proj = track.project(*track.centerline[10])
    assert abs(proj.lateral) < 1e-6
    env = _make_env("medium")
    obs, _info = env.reset(seed=0)
    assert obs.shape == (12,) and obs.dtype == np.float32
    assert np.all(obs >= -1.0) and np.all(obs <= 1.0)
    _obs, _reward, _term, _trunc, info = env.step(1)
    assert "reward_components" in info


def test_gymnasium_check_env_and_reproducibility():
    env = _make_env("easy")
    check_env(env, skip_render_check=True)
    obs1, _ = env.reset(seed=42)
    obs2, _ = env.reset(seed=42)
    assert np.allclose(obs1, obs2)


def test_heuristic_can_finish_straight_track():
    env = _make_env("straight", max_steps=300)
    env.reset(seed=0)
    done = False
    info = {}
    while not done:
        _obs, reward, terminated, truncated, info = env.step(3)
        assert np.isfinite(reward)
        done = terminated or truncated
    assert info["success"] is True


def test_reward_shaping_telescoping_and_timeout():
    fn = RewardFunction(RewardConfig(shaping_beta=1.0, gamma=0.99))
    fn.reset(make_track("straight"))
    obs = np.zeros(12, dtype=np.float32)
    obs[-2] = 1.0
    next_obs = obs.copy()
    next_obs[-2] = 0.9
    # Timeout truncation: Phi(s') must stay real (negative), not jump to zero.
    reward_to, comps_to = fn.compute(
        obs, 1, next_obs, terminated=False, truncated=True,
        info={"success": False, "collision": False},
    )
    expected_shaping = 0.99 * (-0.9) - (-1.0)
    assert np.isclose(comps_to["shaping"], expected_shaping)
    assert reward_to > 0.0

    # True terminal state uses Phi(s')=0.
    _, comps_fin = fn.compute(
        obs, 1, next_obs, terminated=True, truncated=False,
        info={"success": True, "collision": False},
    )
    assert np.isclose(comps_fin["shaping"], 0.0 - (-1.0))
    assert np.isclose(comps_fin["terminal"], 100.0)


def test_reward_telescoping_sum():
    fn = RewardFunction(RewardConfig(shaping_beta=1.0, gamma=0.9))
    fn.reset(make_track("straight"))
    dists = [1.0, 0.8, 0.5, 0.2, 0.0]
    total = 0.0
    for t in range(len(dists) - 1):
        obs = np.zeros(12, dtype=np.float32)
        obs[-2] = dists[t]
        next_obs = np.zeros(12, dtype=np.float32)
        next_obs[-2] = dists[t + 1]
        terminal = t == len(dists) - 2
        _, comps = fn.compute(
            obs, 1, next_obs, terminated=terminal, truncated=False,
            info={"success": terminal, "collision": False},
        )
        total += (0.9**t) * comps["shaping"]
    assert np.isclose(total, -(-dists[0]))


def test_replay_buffer_wrap_around_and_dqn_consistency(tmp_path):
    buf = ReplayBuffer(capacity=3, obs_dim=2, seed=0)
    for i in range(5):
        buf.add(
            Transition(
                np.array([i, i], dtype=np.float32),
                i % 2,
                float(i),
                np.array([i + 1, i + 1], dtype=np.float32),
                False,
                False,
            )
        )
    assert len(buf) == 3
    batch = buf.sample(3)
    assert batch["obs"].shape == (3, 2)
    assert set(batch["actions"].tolist()) <= {0, 1}

    cfg = DQNConfig(
        hidden=(8,), batch_size=4, capacity=20, warmup=0,
        target_interval=2, epsilon_start=0.0, epsilon_end=0.0,
    )
    agent = DQNAgent(2, 2, config=cfg, seed=0)
    obs = np.array([0.5, -0.5], dtype=np.float32)
    for i in range(7):
        agent.observe(Transition(obs, i % 2, 1.0, obs, False, False))
    out = agent.update()
    assert out is not None and np.isfinite(out["loss"])
    assert out["target_syncs"] == 0.0
    agent.observe(Transition(obs, 0, 1.0, obs, False, False))
    out2 = agent.update()
    assert out2["target_syncs"] == 1.0
    assert agent.target_syncs == 1

    # Terminated transitions do not bootstrap; truncated do.
    rewards = torch.tensor([1.0, 1.0])
    next_values = torch.tensor([2.0, 2.0])
    terminated_t = torch.tensor([0.0, 1.0])
    targets = td_targets(rewards, terminated_t, next_values, gamma=0.99)
    assert not np.isclose(targets[0].item(), targets[1].item())
    assert np.isclose(targets[1].item(), 1.0)

    path = tmp_path / "dqn.pt"
    agent.save(path)
    loaded = DQNAgent(2, 2, config=cfg, seed=1)
    loaded.load(path)
    assert np.allclose(agent.act(obs, explore=False), loaded.act(obs, explore=False))
