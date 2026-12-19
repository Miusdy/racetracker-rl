"""Unit tests for tabular Q-learning and state discretization."""
import numpy as np

from racetrack_rl.agents.tabular_q import (
    StateDiscretizer,
    TabularQAgent,
    TabularQConfig,
    estimate_state_space_size,
)


def test_state_space_size_statistics():
    disc = StateDiscretizer()
    assert disc.n_states == 4**3 * 4 * 5 * 5 == 6400
    assert estimate_state_space_size(7, 5, 4, 5, 5) == 5**7 * 4 * 5 * 5 == 7_812_500
    assert estimate_state_space_size(3, 4, 4, 5, 5) == 6400


def test_discretizer_encoding_range_and_bounds():
    disc = StateDiscretizer()
    obs = np.zeros(12, dtype=np.float32)
    obs[2:5] = [0.0, 0.99, 1.0]
    obs[7] = 1.0
    obs[8] = 1.0  # heading sin
    obs[10] = 1.0  # distance
    state = disc.encode(obs)
    assert 0 <= state < disc.n_states
    # Clipping for out-of-range values.
    obs_out = np.full(12, 2.0, dtype=np.float32)
    obs_out[8] = -2.0
    assert 0 <= disc.encode(obs_out) < disc.n_states
    # Different rays produce different states.
    a = np.zeros(12, dtype=np.float32)
    b = a.copy()
    b[3] = 0.9
    assert disc.encode(a) != disc.encode(b)


def _toy_mdp_transition(state: int, action: int) -> tuple[int, float, bool]:
    if action == 1:
        nxt = min(state + 1, 4)
        return nxt, (10.0 if nxt == 4 else -0.1), nxt == 4
    nxt = max(state - 1, 0)
    return nxt, -0.1, False


def test_toy_mdp_converges_to_optimal_policy():
    cfg = TabularQConfig(
        alpha=0.5,
        gamma=0.9,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=400,
        seed=0,
    )
    agent = TabularQAgent(n_states=5, n_actions=2, config=cfg)
    step = 0
    for _ in range(400):
        state = 0
        for _ in range(30):
            action = agent.act(state, explore=True)
            nxt, reward, terminated = _toy_mdp_transition(state, action)
            agent.observe((state, action, reward, nxt, terminated))
            step += 1
            agent.decay_epsilon(step)
            state = nxt
            if terminated:
                break
    for s in range(4):
        assert agent.act(s, explore=False) == 1


def test_truncated_transition_still_bootstraps():
    cfg = TabularQConfig(alpha=1.0, gamma=0.5, epsilon_start=0.0, seed=0)
    agent = TabularQAgent(n_states=2, n_actions=1, config=cfg)
    agent.q_table[1, 0] = 10.0
    # truncated=True but terminated=False: target must include gamma * max Q(s')
    agent.observe((0, 0, 1.0, 1, False, True))
    assert np.isclose(agent.q_table[0, 0], 1.0 + 0.5 * 10.0)
    # terminated=True: no bootstrap.
    agent2 = TabularQAgent(n_states=2, n_actions=1, config=cfg)
    agent2.q_table[1, 0] = 10.0
    agent2.observe((0, 0, 1.0, 1, True, False))
    assert np.isclose(agent2.q_table[0, 0], 1.0)


def test_save_load_consistency_and_determinism(tmp_path):
    disc = StateDiscretizer()
    cfg = TabularQConfig(seed=7, epsilon_start=0.5)
    obs = np.linspace(-1, 1, 12, dtype=np.float32)
    agent = TabularQAgent(discretizer=disc, config=cfg)
    for i in range(5):
        agent.observe((obs, i % 5, float(i), obs * 0.5, False, False))
    path = tmp_path / "q.npz"
    agent.save(path)
    loaded = TabularQAgent(discretizer=disc, config=cfg)
    loaded.load(path)
    assert np.allclose(agent.q_table, loaded.q_table)
    assert agent.act(obs, explore=False) == loaded.act(obs, explore=False)

    a1 = TabularQAgent(discretizer=disc, config=TabularQConfig(seed=11))
    a2 = TabularQAgent(discretizer=disc, config=TabularQConfig(seed=11))
    actions1 = [a1.act(obs, explore=True) for _ in range(20)]
    actions2 = [a2.act(obs, explore=True) for _ in range(20)]
    assert actions1 == actions2
