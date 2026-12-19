"""RaceEnv 单测：空间、观测、动作、终止/截断、赛道切换、渲染与复现性。"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from racetrack_rl.envs.race_env import (
    DISCRETE_ACTION_NAMES,
    DISCRETE_ACTIONS,
    RaceEnv,
)
from racetrack_rl.envs.sensors import ray_angles_deg
from racetrack_rl.envs.track import make_track

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 构造与空间
# ---------------------------------------------------------------------------


def test_discrete_action_table_matches_background() -> None:
    assert len(DISCRETE_ACTION_NAMES) == 5
    expected = np.array(
        [[-1.0, 0.4], [0.0, 0.4], [1.0, 0.4], [0.0, 1.0], [0.0, -0.6]], dtype=np.float32
    )
    np.testing.assert_allclose(DISCRETE_ACTIONS, expected)
    np.testing.assert_allclose([row[0] for row in DISCRETE_ACTIONS], [-1, 0, 1, 0, 0])
    np.testing.assert_allclose([row[1] for row in DISCRETE_ACTIONS], [0.4, 0.4, 0.4, 1.0, -0.6])


def test_default_spaces_and_construction_variants(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward)
    assert env.observation_space.shape == (12,)
    assert env.observation_space.dtype == np.float32
    assert int(env.action_space.n) == 5
    assert env.obs_dim == 12

    env2 = RaceEnv("easy", dummy_reward)
    assert env2.track.name == "easy"
    env3 = RaceEnv(None, dummy_reward, track_id="hard")
    assert env3.track.name == "hard"


def test_ray_count_configuration_changes_observation_dim(dummy_reward) -> None:
    for n_rays, expected_dim in [(5, 10), (7, 12), (11, 16)]:
        env = RaceEnv(
            make_track("straight"), dummy_reward, ray_angles_deg=ray_angles_deg(n_rays)
        )
        obs, _ = env.reset(seed=0)
        assert env.observation_space.shape == (expected_dim,)
        assert obs.shape == (expected_dim,)
        assert obs.dtype == np.float32
        assert env.observation_space.contains(obs)


def test_continuous_action_mode(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward, action_mode="continuous")
    assert env.action_space.shape == (2,)
    assert env.action_space.dtype == np.float32
    np.testing.assert_allclose(env.action_space.low, [-1.0, -1.0])
    np.testing.assert_allclose(env.action_space.high, [1.0, 1.0])

    obs, _ = env.reset(seed=0)
    obs, _, term, trunc, info = env.step(np.array([0.0, 1.0], dtype=np.float32))
    assert not term and not trunc
    assert info["speed"] > 0.0

    # steer=+1 右转：航向角应减小
    psi0 = env.car.state.psi
    env.step(np.array([1.0, 0.5], dtype=np.float32))
    assert env.car.state.psi < psi0

    with pytest.raises(ValueError):
        env.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    with pytest.raises(ValueError):
        env.step(np.array([2.0, 0.0], dtype=np.float32))


def test_invalid_arguments(dummy_reward) -> None:
    with pytest.raises(TypeError):
        RaceEnv(make_track("straight"), None)
    with pytest.raises(TypeError):
        RaceEnv(make_track("straight"), object())
    with pytest.raises(ValueError):
        RaceEnv(make_track("straight"), dummy_reward, action_mode="discrete3")
    with pytest.raises(ValueError):
        RaceEnv(make_track("straight"), dummy_reward, render_mode="ansi")
    with pytest.raises(ValueError):
        RaceEnv(make_track("straight"), dummy_reward, max_steps=0)
    with pytest.raises(ValueError):
        RaceEnv(make_track("straight"), dummy_reward, max_range=0.0)
    with pytest.raises(ValueError):
        RaceEnv(make_track("straight"), dummy_reward, finish_threshold=-1.0)
    with pytest.raises(ValueError):
        RaceEnv(make_track("straight"), dummy_reward, start_jitter=-0.5)
    with pytest.raises(ValueError):
        RaceEnv(make_track("straight"), dummy_reward, ray_angles_deg=[])
    with pytest.raises(ValueError):
        RaceEnv(make_track("straight"), dummy_reward, projection_window=0)
    with pytest.raises(TypeError):
        RaceEnv(123, dummy_reward)  # type: ignore[arg-type]
    # 赛道太窄容不下车辆
    with pytest.raises(ValueError):
        RaceEnv(make_track("straight", width=0.5), dummy_reward)

    # 离散动作必须为有限整数：小数不能被 int(...) 静默截断成合法动作
    env = RaceEnv(make_track("straight"), dummy_reward)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(1.7)
    for bad_action in (
        1.5,
        1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "1",
        np.array(1.7),
        np.array([1.7], dtype=np.float32),
        np.array([1.0]),
    ):
        with pytest.raises(ValueError):
            env.step(bad_action)
    # 非法动作不应推进环境状态：之后传入合法整数仍能正常走第一步
    _obs, _reward, _term, _trunc, info = env.step(1)
    assert info["step"] == 1
    # numpy 整数 / 单元素整数数组仍然合法
    env.reset(seed=0)
    env.step(np.int64(3))
    env.step(np.array([2], dtype=np.int64))


# ---------------------------------------------------------------------------
# reset / 观测
# ---------------------------------------------------------------------------


def test_reset_contract_and_start_observation(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward)
    obs, info = env.reset(seed=0)

    assert obs.dtype == np.float32 and obs.shape == (12,)
    assert env.observation_space.contains(obs)
    assert len(dummy_reward.reset_tracks) == 1
    assert dummy_reward.reset_tracks[0] is env.track
    assert dummy_reward.calls == []  # reset 不应触发奖励计算

    assert info["step"] == 0
    assert info["track_id"] == "straight"
    assert info["terminal_reason"] == "none"
    assert info["success"] is False and info["collision"] is False
    assert info["speed"] == pytest.approx(0.0)
    assert info["lateral"] == pytest.approx(0.0, abs=1e-9)
    assert info["d_remaining"] == pytest.approx(env.track.length)
    assert np.allclose(env.car.state.as_array()[:2], [0.0, 0.0])

    # 直道起点：7 条射线归一化距离 = [半宽/量程, ..., 正前未命中=1.0, ...]
    half = env.track.half_width
    expected_rays = np.array(
        [half, half / math.sin(math.radians(60)), half / math.sin(math.radians(30)), 12.0,
         half / math.sin(math.radians(30)), half / math.sin(math.radians(60)), half]
    ) / env.max_range
    np.testing.assert_allclose(obs[:7], expected_rays, atol=1e-4)
    # 速度 0、航向误差 0、距终点 1.0、横向偏移 0
    np.testing.assert_allclose(obs[7:], [0.0, 0.0, 1.0, 1.0, 0.0], atol=1e-6)


def test_step_before_reset_raises(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward)
    with pytest.raises(RuntimeError):
        env.step(0)
    with pytest.raises(ValueError):
        env.reset(seed=0)
        env.step(99)


def test_step_reward_contract_and_info(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward)
    obs0, _ = env.reset(seed=0)
    next_obs, reward, terminated, truncated, info = env.step(3)

    assert len(dummy_reward.calls) == 1
    call = dummy_reward.calls[0]
    assert np.array_equal(call["obs"], obs0)
    assert np.array_equal(call["next_obs"], next_obs)
    assert call["action"] == 3
    assert call["terminated"] is False and call["truncated"] is False
    assert call["info"]["step"] == 1
    assert call["info"]["terminal_reason"] == "none"
    assert call["info"]["speed"] > 0.0

    assert reward == pytest.approx(0.0) and isinstance(reward, float)
    assert terminated is False and truncated is False
    assert info["reward_components"] == {"zero": 0.0}
    assert env.observation_space.contains(next_obs)
    for key in (
        "step", "track_id", "track_length", "terminal_reason", "success", "collision",
        "speed", "lateral", "s", "d_remaining", "prev_d_remaining", "heading_error",
        "max_lateral", "car_state", "reward_components",
    ):
        assert key in info
    assert info["prev_d_remaining"] > info["d_remaining"]  # 加速前进了
    assert info["s"] > 0.0


# ---------------------------------------------------------------------------
# 终止 / 截断
# ---------------------------------------------------------------------------


def test_reach_goal_on_straight(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward)
    env.reset(seed=0)
    for _ in range(300):
        obs, _reward, terminated, truncated, info = env.step(3)  # 加速
        if terminated or truncated:
            break
    assert info["terminal_reason"] == "goal"
    assert terminated is True and truncated is False
    assert info["success"] is True and info["collision"] is False
    assert info["step"] < 200
    assert info["d_remaining"] <= env.finish_threshold
    # 观测中的距终点归一化分量与剩余距离一致（到达阈值内，不要求恰好为 0）
    assert obs[-2] == pytest.approx(info["d_remaining"] / env.track.length, rel=1e-5)
    assert 0.0 <= obs[-2] <= env.finish_threshold / env.track.length + 1e-6
    # 到达终点后继续 step 应报错，reset 后可继续
    with pytest.raises(RuntimeError):
        env.step(0)
    obs2, info2 = env.reset(seed=0)
    assert info2["step"] == 0 and env.observation_space.contains(obs2)


def test_crash_by_turning_left_and_right(dummy_reward) -> None:
    for action, sign in [(0, +1.0), (2, -1.0)]:
        env = RaceEnv(make_track("straight"), dummy_reward, max_steps=500)
        env.reset(seed=0)
        for _ in range(500):
            obs, _reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        assert info["terminal_reason"] == "crash"
        assert terminated is True and truncated is False
        assert info["collision"] is True and info["success"] is False
        assert info["lateral"] * sign > env.max_lateral
        assert env.observation_space.contains(obs)
        assert np.all(np.isfinite(obs))
        assert -1.0 <= float(obs[-1]) <= 1.0


def test_timeout_is_truncated_not_terminated_and_keeps_potential(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward, max_steps=7)
    env.reset(seed=0)
    for i in range(7):
        obs, _reward, terminated, truncated, info = env.step(1)
        if i < 6:
            assert terminated is False and truncated is False
    assert info["step"] == 7
    assert info["terminal_reason"] == "timeout"
    assert truncated is True and terminated is False
    assert info["success"] is False and info["collision"] is False
    # 超时不是真正终止：剩余距离仍为真实正值，且与观测中的归一化分量一致
    assert 0.0 < info["d_remaining"] < env.track.length
    assert info["d_remaining"] == pytest.approx(obs[-2] * env.track.length, rel=1e-5)
    assert info["prev_d_remaining"] > info["d_remaining"]
    with pytest.raises(RuntimeError):
        env.step(1)


def test_finish_takes_priority_at_threshold(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward, finish_threshold=20.0)
    env.reset(seed=0)
    for _ in range(300):
        _obs, _r, terminated, truncated, info = env.step(3)
        if terminated or truncated:
            break
    assert info["terminal_reason"] == "goal"
    assert info["d_remaining"] <= 20.0
    assert info["step"] < 100


def test_discrete_brake_and_accelerate_actions(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward)
    env.reset(seed=0)
    for _ in range(30):
        _obs, _r, term, trunc, info = env.step(3)  # 加速到满速
        assert not term and not trunc
    assert info["speed"] == pytest.approx(env.car_config.v_max)

    obs, _r, term, trunc, info = env.step(4)  # 刹车（离散动作 longitudinal=-0.6）
    assert not term and not trunc
    expected_speed = max(
        0.0, env.car_config.v_max - 0.6 * env.car_config.brake_decel * env.car_config.dt
    )
    assert info["speed"] == pytest.approx(expected_speed)

    # 连续模式下的前进/刹车方向与离散一致
    env_c = RaceEnv(make_track("straight"), dummy_reward, action_mode="continuous")
    env_c.reset(seed=0)
    for _ in range(30):
        env_c.step(np.array([0.0, 1.0], dtype=np.float32))
    v_full = env_c.car.state.v
    env_c.step(np.array([0.0, -0.6], dtype=np.float32))
    assert env_c.car.state.v == pytest.approx(v_full - 0.6 * env_c.car_config.brake_decel * env_c.car_config.dt)


# ---------------------------------------------------------------------------
# 赛道切换 / 复现性 / 随机性
# ---------------------------------------------------------------------------


def test_track_switch_via_reset_options(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward)
    env.reset(seed=0)
    obs, info = env.reset(seed=0, options={"track_id": "easy"})
    assert env.track.name == "easy"
    assert info["track_id"] == "easy"
    assert info["track_length"] == pytest.approx(env.track.length)
    assert obs.shape == (12,) and env.observation_space.contains(obs)
    assert len(dummy_reward.reset_tracks) == 2
    assert dummy_reward.reset_tracks[-1].name == "easy"
    assert env.max_lateral == pytest.approx(env.track.half_width - env.car.radius)

    # 每次 reset 都会调用 reward_fn.reset(track)；切换为相同 track_id 时不重建赛道
    env.reset(seed=0, options={"track_id": "easy"})
    assert len(dummy_reward.reset_tracks) == 3
    assert dummy_reward.reset_tracks[-1].name == "easy"
    env.reset(seed=0, options={"track_id": "easy"})
    assert len(dummy_reward.reset_tracks) == 4

    with pytest.raises(ValueError):
        env.reset(seed=0, options={"track_id": "unknown-track"})
    assert env.track.name == "easy"

    obs, info = env.reset(seed=0, options={"track_id": "straight"})
    assert env.track.name == "straight" and info["track_id"] == "straight"
    assert dummy_reward.reset_tracks[-1].name == "straight"


def test_same_seed_reproduces_rollout(dummy_reward) -> None:
    actions = [3, 3, 3, 2, 1, 3, 0, 1, 2, 3, 4, 1, 3, 3, 2, 1, 3, 0]
    rollouts = []
    for _ in range(2):
        env = RaceEnv(make_track("medium"), dummy_reward)
        obs, info = env.reset(seed=123)
        trace = [(obs.copy(), info["lateral"], info["s"])]
        for action in actions:
            obs, reward, terminated, truncated, info = env.step(action)
            trace.append((obs.copy(), info["lateral"], info["s"], reward, terminated, truncated))
            if terminated or truncated:
                break
        rollouts.append(trace)
    assert len(rollouts[0]) == len(rollouts[1])
    for left, right in zip(rollouts[0], rollouts[1]):
        assert np.array_equal(left[0], right[0])
        assert left[1:] == right[1:]


def test_start_jitter_controlled_by_seed(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward, start_jitter=1.0)
    _, info_a = env.reset(seed=5)
    _, info_b = env.reset(seed=5)
    _, info_c = env.reset(seed=6)
    assert info_a["lateral"] == pytest.approx(info_b["lateral"])
    assert abs(info_a["lateral"]) <= 1.0 + 1e-6
    assert info_a["lateral"] != info_c["lateral"] or info_b["lateral"] != info_c["lateral"]


@pytest.mark.parametrize("track_id", ["straight", "easy", "medium", "hard"])
def test_observation_bounds_over_random_rollout(track_id: str, dummy_reward) -> None:
    env = RaceEnv(make_track(track_id), dummy_reward, max_steps=400)
    rng = np.random.default_rng(7)
    obs, _ = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    for _ in range(400):
        obs, _r, terminated, truncated, info = env.step(int(rng.integers(0, 5)))
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        assert env.observation_space.contains(obs)
        assert 0.0 <= obs[7] <= 1.0
        assert 0.0 <= obs[10] <= 1.0
        assert -1.0 <= obs[11] <= 1.0
        assert info["terminal_reason"] in {"none", "goal", "crash", "timeout"}
        if terminated or truncated:
            break


def test_check_env_gymnasium_compliance(dummy_reward) -> None:
    for track_id in ("straight", "medium"):
        env = RaceEnv(make_track(track_id), dummy_reward)
        check_env(env, skip_render_check=True)
    env_c = RaceEnv(make_track("straight"), dummy_reward, action_mode="continuous")
    check_env(env_c, skip_render_check=True)


# ---------------------------------------------------------------------------
# 渲染与导入隔离
# ---------------------------------------------------------------------------


def test_render_none_returns_none(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward)
    env.reset(seed=0)
    assert env.render() is None


def test_render_rgb_array(dummy_reward) -> None:
    env = RaceEnv(make_track("medium"), dummy_reward, render_mode="rgb_array")
    env.reset(seed=0)
    env.step(3)
    frame = env.render()
    assert isinstance(frame, np.ndarray)
    assert frame.shape == (720, 960, 3)
    assert frame.dtype == np.uint8
    # 画面中应同时存在背景色与路面/车辆等非背景色
    colors = frame.reshape(-1, 3)
    assert len(np.unique(colors, axis=0)) > 10
    env.close()


def test_render_human_headless(dummy_reward) -> None:
    env = RaceEnv(make_track("straight"), dummy_reward, render_mode="human")
    env.reset(seed=0)
    env.step(3)
    assert env.render() is None
    env.close()


def test_training_path_does_not_import_pygame() -> None:
    code = (
        "import sys;"
        "from racetrack_rl.envs.track import make_track;"
        "from racetrack_rl.envs.race_env import RaceEnv;"
        "R=type('R',(),{'reset':lambda self,t:None,'compute':lambda self,o,a,no,te,tr,i:(0.0,{})});"
        "env=RaceEnv(make_track('medium'), R());"
        "env.reset(seed=0); env.step(3); env.step(1);"
        "assert 'pygame' not in sys.modules, sorted(k for k in sys.modules if 'pygame' in k)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
