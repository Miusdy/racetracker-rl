"""RewardFunction 单元测试：分量数值、势能塑形不变性与超时截断处理。"""

from __future__ import annotations

import math

import pytest

from racetrack_rl.envs.rewards import RewardConfig, RewardFunction

GAMMA = 0.99
ALIVE = 0.1
FORWARD = 0.5
GOAL = 100.0
CRASH = -10.0


def make_obs(
    progress: float,
    speed: float = 0.5,
    heading_sin: float = 0.0,
    heading_cos: float = 1.0,
    lateral: float = 0.0,
    n_rays: int = 7,
) -> list[float]:
    """构造观测向量；progress = 剩余距离比例 d/L（起点 1，终点 0）。"""
    rays = [0.8] * n_rays
    return rays + [speed, heading_sin, heading_cos, progress, lateral]


def test_non_terminal_components_and_info():
    rf = RewardFunction()
    obs = make_obs(progress=0.8, speed=0.6, heading_cos=0.5)
    next_obs = make_obs(progress=0.7, speed=0.6, heading_cos=0.5)
    info: dict = {"reached_goal": False}

    reward, comp = rf.compute(obs, 0, next_obs, False, False, info)

    assert comp["alive"] == pytest.approx(ALIVE)
    assert comp["forward"] == pytest.approx(FORWARD * 0.6 * 0.5)
    assert comp["terminal"] == pytest.approx(0.0)
    # Phi(s) = -0.8, Phi(s') = -0.7
    expected_shape = GAMMA * (-0.7) - (-0.8)
    assert comp["shaping"] == pytest.approx(expected_shape)
    assert comp["total"] == pytest.approx(reward)
    assert reward == pytest.approx(ALIVE + FORWARD * 0.6 * 0.5 + expected_shape)
    # info["reward_components"] 必须被写入，且与返回值一致
    assert info["reward_components"] == pytest.approx(comp)


def test_goal_terminal_reward_and_zero_potential():
    rf = RewardFunction()
    obs = make_obs(progress=0.05, speed=0.4, heading_cos=1.0)
    next_obs = make_obs(progress=0.0, speed=0.4, heading_cos=1.0)

    reward, comp = rf.compute(
        obs, 3, next_obs, terminated=True, truncated=False,
        info={"reached_goal": True},
    )

    assert comp["alive"] == pytest.approx(ALIVE)
    assert comp["forward"] == pytest.approx(FORWARD * 0.4)
    assert comp["terminal"] == pytest.approx(GOAL)
    # 终止状态 Phi(s') = 0，r_shape = 0 - Phi(s) = d(s)/L
    assert comp["shaping"] == pytest.approx(0.05)
    assert reward == pytest.approx(ALIVE + FORWARD * 0.4 + GOAL + 0.05)


def test_crash_terminal_excludes_alive_and_applies_penalty():
    rf = RewardFunction()
    obs = make_obs(progress=0.6, speed=0.8, heading_cos=0.25)
    next_obs = make_obs(progress=0.5, speed=0.0, heading_cos=0.25)

    reward, comp = rf.compute(
        obs, 0, next_obs, terminated=True, truncated=False,
        info={"reached_goal": False},
    )

    assert comp["alive"] == 0.0
    # 撞墙步仍按 next_obs 计算前进奖励（速度为 0 时该项为 0）
    assert comp["forward"] == pytest.approx(0.0)
    assert comp["terminal"] == pytest.approx(CRASH)
    # terminated 时 Phi(s') = 0，即使 next_obs 的剩余距离非零
    assert comp["shaping"] == pytest.approx(0.6)
    assert reward == pytest.approx(CRASH + 0.6)


def test_timeout_keeps_real_potential_and_does_not_jump():
    """超时截断不得把 Phi(s') 置零，否则会产生正势能跳变奖励。"""
    rf = RewardFunction()
    obs = make_obs(progress=0.4, speed=0.3, heading_cos=1.0)
    next_obs = make_obs(progress=0.3, speed=0.3, heading_cos=1.0)

    _, comp_timeout = rf.compute(obs, 1, next_obs, False, True, {})
    _, comp_normal = rf.compute(obs, 1, next_obs, False, False, {})

    expected = GAMMA * (-0.3) - (-0.4)  # = 0.103
    assert comp_timeout["shaping"] == pytest.approx(expected)
    assert comp_timeout["terminal"] == pytest.approx(0.0)
    # 超时与非超时在奖励上完全一致（二者都不终止）
    assert comp_timeout["shaping"] == pytest.approx(comp_normal["shaping"])

    # 若错误地把超时当终止：r_shape 会变成 0.4，正跳变约 0.297
    wrong_zero_potential = 0.0 - (-0.4)
    assert comp_timeout["shaping"] != pytest.approx(wrong_zero_potential)
    assert wrong_zero_potential - comp_timeout["shaping"] == pytest.approx(
        GAMMA * 0.3
    )


def test_stuck_at_timeout_has_no_large_positive_jump():
    """原地不动直到超时：仅得到微小的 (1-gamma)*d/L 项，而非 d/L 跳变。"""
    rf = RewardFunction()
    obs = make_obs(progress=0.5, speed=0.0)
    next_obs = make_obs(progress=0.5, speed=0.0)

    _, comp = rf.compute(obs, 4, next_obs, False, True, {})

    assert comp["shaping"] == pytest.approx(0.5 * (1 - GAMMA))
    assert comp["shaping"] == pytest.approx(0.005)
    assert comp["terminal"] == pytest.approx(0.0)


def test_terminated_takes_precedence_over_truncated():
    """同时 terminated 与 truncated 时按真正终止处理：Phi(s')=0。"""
    rf = RewardFunction()
    obs = make_obs(progress=0.02)
    next_obs = make_obs(progress=0.0)

    _, comp = rf.compute(
        obs, 3, next_obs, terminated=True, truncated=True,
        info={"reached_goal": True},
    )

    assert comp["terminal"] == pytest.approx(GOAL)
    assert comp["shaping"] == pytest.approx(0.02)


def test_beta_zero_disables_shaping():
    rf = RewardFunction(RewardConfig(shaping_beta=0.0))
    obs = make_obs(progress=0.8)
    next_obs = make_obs(progress=0.6)

    reward, comp = rf.compute(obs, 1, next_obs, False, False, {})

    assert comp["shaping"] == 0.0
    assert reward == pytest.approx(ALIVE + FORWARD * 0.5)


def test_config_validation():
    with pytest.raises(ValueError):
        RewardConfig(shaping_beta=0.5)
    with pytest.raises(ValueError):
        RewardConfig(gamma=1.5)
    with pytest.raises(ValueError):
        RewardConfig(gamma=-0.1)
    with pytest.raises(ValueError):
        RewardConfig(alive_reward=-0.1)


def test_reset_records_track():
    rf = RewardFunction()

    class DummyTrack:
        length = 120.0

    track = DummyTrack()
    rf.reset(track)
    assert rf.track is track


def test_obs_ray_count_agnostic():
    rf = RewardFunction()
    next7 = make_obs(progress=0.6, speed=0.5, heading_cos=1.0, n_rays=7)
    next5 = make_obs(progress=0.6, speed=0.5, heading_cos=1.0, n_rays=5)
    next11 = make_obs(progress=0.6, speed=0.5, heading_cos=1.0, n_rays=11)
    obs7 = make_obs(progress=0.7, n_rays=7)
    obs5 = make_obs(progress=0.7, n_rays=5)
    obs11 = make_obs(progress=0.7, n_rays=11)

    r7, _ = rf.compute(obs7, 1, next7, False, False, {})
    r5, _ = rf.compute(obs5, 1, next5, False, False, {})
    r11, _ = rf.compute(obs11, 1, next11, False, False, {})
    assert r7 == pytest.approx(r5)
    assert r7 == pytest.approx(r11)


def test_telescoping_sum_equals_minus_phi_s0():
    """沿轨迹的塑形回报和等于 -Phi(s_0) = d(s_0)/L，与策略无关。"""
    rf = RewardFunction()
    progresses = [1.0, 0.75, 0.5, 0.2, 0.0]
    shapings = []
    for t in range(len(progresses) - 1):
        is_final = t == len(progresses) - 2
        info = {"reached_goal": True} if is_final else {"reached_goal": False}
        _, comp = rf.compute(
            make_obs(progresses[t]),
            1,
            make_obs(progresses[t + 1]),
            terminated=is_final,
            truncated=False,
            info=info,
        )
        shapings.append(comp["shaping"])
    discounts = [GAMMA ** t for t in range(len(shapings))]
    total = sum(d * s for d, s in zip(discounts, shapings))
    assert total == pytest.approx(1.0)  # -Phi(s_0) = d(s_0)/L = 1.0


def _value_iteration(rf: RewardFunction, gamma: float) -> tuple[dict, dict]:
    """在玩具 MDP 上用价值迭代求 Q 值与最优动作。

    状态 0,1,2 为非终止状态，状态 3 为终点；剩余距离比例分别为 1.0, 0.6, 0.25, 0.0。
    每个状态有两个动作：0 = 前进（0→1→2→3），1 = 原地等待（留在当前状态）。
    """
    progress = {0: 1.0, 1: 0.6, 2: 0.25, 3: 0.0}
    transitions = {
        (0, 0): 1, (0, 1): 0,
        (1, 0): 2, (1, 1): 1,
        (2, 0): 3, (2, 1): 2,
    }
    rewards: dict[tuple[int, int], float] = {}
    for (s, a), s_next in transitions.items():
        goal = s_next == 3
        info = {"reached_goal": goal}
        r, _ = rf.compute(
            make_obs(progress[s]), a, make_obs(progress[s_next]),
            terminated=goal, truncated=False, info=info,
        )
        rewards[(s, a)] = r

    v = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    for _ in range(5000):
        new_v = dict(v)
        for s in (0, 1, 2):
            best = -math.inf
            for a in (0, 1):
                s_next = transitions[(s, a)]
                val = rewards[(s, a)] + gamma * (0.0 if s_next == 3 else v[s_next])
                best = max(best, val)
            new_v[s] = best
        if max(abs(new_v[s] - v[s]) for s in (0, 1, 2)) < 1e-12:
            v = new_v
            break
        v = new_v

    q = {}
    for s in (0, 1, 2):
        for a in (0, 1):
            s_next = transitions[(s, a)]
            q[(s, a)] = rewards[(s, a)] + gamma * (0.0 if s_next == 3 else v[s_next])

    policy = {s: max((0, 1), key=lambda a: q[(s, a)]) for s in (0, 1, 2)}
    return q, policy


def test_toy_mdp_policy_invariance_and_q_shift():
    """势能塑形不改变最优动作，且 Q'(s,a) = Q(s,a) - Phi(s)。"""
    base_rf = RewardFunction(RewardConfig(shaping_beta=0.0))
    shaped_rf = RewardFunction(RewardConfig(shaping_beta=1.0))

    q_base, policy_base = _value_iteration(base_rf, GAMMA)
    q_shaped, policy_shaped = _value_iteration(shaped_rf, GAMMA)

    assert policy_base == policy_shaped
    assert policy_base == {0: 0, 1: 0, 2: 0}  # 两个版本的最优动作都是前进

    phi = {0: -1.0, 1: -0.6, 2: -0.25}  # Phi(s) = -d/L
    for s in (0, 1, 2):
        for a in (0, 1):
            assert q_shaped[(s, a)] == pytest.approx(q_base[(s, a)] - phi[s], abs=1e-9)
