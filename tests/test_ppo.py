"""Unit tests for PPO components and continuous-action PPO smoke test."""
import numpy as np
import pytest

from racetrack_rl.agents.ppo import PPOAgent, PPOConfig, compute_gae


def test_compute_gae_exact_values():
    rewards = [1.0, 1.0]
    values = [0.5, 0.5]
    next_values = [0.2, 0.3]
    terminated = [False, True]
    adv, ret = compute_gae(rewards, values, terminated, next_values, gamma=0.9, gae_lambda=1.0)
    # t=1: delta = 1 + 0 - 0.5 = 0.5 ; t=0: delta = 1 + 0.9*0.2 - 0.5 = 0.68
    expected_adv = [0.68 + 0.9 * 0.5, 0.5]
    assert np.allclose(adv, expected_adv)
    assert np.allclose(ret, np.array(expected_adv) + np.array(values))


def test_compute_gae_truncated_bootstraps():
    adv_t, _ = compute_gae([0.0], [1.0], [False], [2.0], gamma=0.9, gae_lambda=0.95)
    assert np.isclose(adv_t[0], 0.9 * 2.0 - 1.0)
    adv_term, _ = compute_gae([0.0], [1.0], [True], [2.0], gamma=0.9, gae_lambda=0.95)
    assert np.isclose(adv_term[0], -1.0)


def test_ppo_update_smoke_and_save_load(tmp_path):
    import gymnasium as gym

    env = gym.make("Pendulum-v1")
    cfg = PPOConfig(
        obs_dim=3,
        act_dim=1,
        hidden_sizes=(16, 16),
        n_steps=64,
        epochs=2,
        minibatch_size=32,
        seed=0,
        ent_coef=0.01,
    )
    agent = PPOAgent(config=cfg, seed=0)
    obs, _ = env.reset(seed=0)
    for _ in range(64):
        action = agent.act(obs, explore=True)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        agent.observe(
            {
                "obs": obs,
                "reward": reward,
                "next_obs": next_obs,
                "terminated": terminated,
                "truncated": truncated,
            }
        )
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset(seed=1)
    stats = agent.update()
    assert stats is not None
    for key in ("actor_loss", "value_loss", "entropy", "clip_fraction", "approx_kl"):
        assert key in stats and np.isfinite(stats[key])
    assert agent.update_count == 1
    assert agent.buffer_size() == 0

    test_obs = np.zeros(3, dtype=np.float32)
    a1 = agent.act(test_obs, explore=False)
    path = tmp_path / "ppo.pt"
    agent.save(path)
    loaded = PPOAgent(config=cfg, seed=1)
    loaded.load(path)
    a2 = loaded.act(test_obs, explore=False)
    assert np.allclose(a1, a2)
    env.close()


def test_ppo_config_from_dict():
    cfg = PPOConfig.from_dict({"obs_dim": 4, "act_dim": 2, "hidden_sizes": [32, 32]})
    assert cfg.obs_dim == 4 and cfg.act_dim == 2
    assert cfg.hidden_sizes == (32, 32)
