"""wrappers.py 单元测试：RunningMeanStd 与 ObsNormWrapper。"""

from __future__ import annotations

import numpy as np
import pytest
import gymnasium as gym
from gymnasium import spaces

from racetrack_rl.envs.wrappers import ObsNormWrapper, RunningMeanStd


class SequenceEnv(gym.Env):
    """按顺序返回预设观测的极简环境，用于验证 wrapper 的观测变换。"""

    metadata = {"render_modes": []}

    def __init__(self, observations) -> None:
        arr = np.asarray(observations, dtype=np.float32)
        if arr.ndim < 2:
            raise ValueError("observations 至少为二维数组 (n, *obs_shape)")
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=arr.shape[1:], dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)
        self._obs = arr
        self._idx = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._idx = 0
        return self._obs[0].copy(), {"reset": True}

    def step(self, action):
        self._idx = min(self._idx + 1, len(self._obs) - 1)
        return (
            self._obs[self._idx].copy(),
            1.5,
            False,
            False,
            {"idx": self._idx},
        )


# ---------------------------------------------------------------------------
# RunningMeanStd
# ---------------------------------------------------------------------------


def test_running_stats_single_updates_match_numpy():
    data = np.array(
        [[1.0, 2.0, 3.0], [3.0, 5.0, 7.0], [5.0, 4.0, 9.0], [7.0, 8.0, 11.0]],
        dtype=np.float64,
    )
    rms = RunningMeanStd(shape=(3,), epsilon=1e-4)
    for row in data:
        rms.update(row)

    assert rms.count == 4.0
    np.testing.assert_allclose(rms.mean, data.mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(rms.var, data.var(axis=0), atol=1e-10)
    assert rms.mean.shape == (3,)
    assert rms.var.shape == (3,)


def test_running_stats_batch_and_chunked_updates_equivalent():
    data = np.array(
        [[1.0, 2.0], [3.0, 5.0], [5.0, 4.0], [7.0, 8.0]], dtype=np.float64
    )

    batch = RunningMeanStd(shape=(2,))
    batch.update(data)

    chunked = RunningMeanStd(shape=(2,))
    chunked.update(data[:2])
    chunked.update(data[2:])

    for other in (chunked,):
        assert other.count == batch.count == 4.0
        np.testing.assert_allclose(other.mean, batch.mean, atol=1e-10)
        np.testing.assert_allclose(other.var, batch.var, atol=1e-10)


def test_running_stats_scalar_shape():
    rms = RunningMeanStd(shape=())
    for value in (1.0, 3.0, 5.0):
        rms.update(value)

    assert rms.count == 3.0
    assert rms.mean.shape == ()
    np.testing.assert_allclose(rms.mean, 3.0)
    np.testing.assert_allclose(rms.var, 8.0 / 3.0, atol=1e-10)

    # 一次传入批量标量
    rms2 = RunningMeanStd(shape=())
    rms2.update([1.0, 3.0, 5.0])
    np.testing.assert_allclose(rms2.mean, rms.mean, atol=1e-10)
    np.testing.assert_allclose(rms2.var, rms.var, atol=1e-10)

    out = rms.normalize(6.0, clip=None)
    expected = (6.0 - 3.0) / np.sqrt(8.0 / 3.0 + 1e-4)
    assert out.dtype == np.float32
    np.testing.assert_allclose(float(out), expected, rtol=1e-6)


def test_normalize_known_value_and_dtype():
    rms = RunningMeanStd(shape=(2,), epsilon=1e-4)
    rms.update([[0.0, 0.0], [2.0, 2.0]])

    out = rms.normalize([2.0, 0.0], clip=None)

    expected = np.array([1.0, -1.0]) / np.sqrt(1.0 + 1e-4)
    assert out.dtype == np.float32
    assert out.shape == (2,)
    np.testing.assert_allclose(out, expected, rtol=1e-6)


def test_normalize_clip_and_validation():
    rms = RunningMeanStd(shape=(2,), epsilon=1e-4)
    rms.update([2.0, 4.0])  # var = 0，std = 0.01

    clipped = rms.normalize([102.0, -96.0], clip=5.0)
    assert clipped.dtype == np.float32
    np.testing.assert_allclose(clipped, [5.0, -5.0])

    unclipped = rms.normalize([102.0, -96.0], clip=None)
    np.testing.assert_allclose(unclipped, [10000.0, -10000.0], rtol=1e-4)

    with pytest.raises(ValueError):
        rms.normalize([1.0, 2.0], clip=0)
    with pytest.raises(ValueError):
        rms.normalize([1.0, 2.0], clip=-1.0)
    with pytest.raises(ValueError):
        rms.normalize([1.0, 2.0], clip=True)


def test_update_rejects_incompatible_shape():
    rms = RunningMeanStd(shape=(2,))
    with pytest.raises(ValueError):
        rms.update([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        rms.update(np.zeros((2, 3)))
    assert rms.count == 0.0


def test_running_stats_constructor_validation():
    with pytest.raises(ValueError):
        RunningMeanStd(shape=(-1,))
    with pytest.raises(ValueError):
        RunningMeanStd(shape=(True,))
    with pytest.raises(ValueError):
        RunningMeanStd(shape=(2,), epsilon=0.0)
    with pytest.raises(ValueError):
        RunningMeanStd(shape=(2,), epsilon=-1e-4)
    with pytest.raises(ValueError):
        RunningMeanStd(shape=(2,), epsilon=True)


def test_state_dict_roundtrip_and_isolation():
    rms = RunningMeanStd(shape=(2,), epsilon=1e-4)
    rms.update([[1.0, 2.0], [3.0, 6.0], [5.0, 8.0]])

    state = rms.state_dict()
    restored = RunningMeanStd(shape=(2,), epsilon=1e-4)
    restored.load_state_dict(state)

    assert restored.count == rms.count
    np.testing.assert_allclose(restored.mean, rms.mean)
    np.testing.assert_allclose(restored.var, rms.var)
    np.testing.assert_allclose(
        restored.normalize([4.0, 5.0], clip=None),
        rms.normalize([4.0, 5.0], clip=None),
    )

    # state_dict 返回副本：改动 state 不影响原对象
    state["mean"][0] = 999.0
    state["var"][0] = 999.0
    np.testing.assert_allclose(rms.mean, [3.0, 16.0 / 3.0])
    assert rms.var[0] < 999.0


def test_load_state_dict_validation():
    rms = RunningMeanStd(shape=(2,))
    valid = {"count": 2.0, "mean": np.zeros(2), "var": np.ones(2)}

    with pytest.raises(ValueError, match="mean"):
        rms.load_state_dict({**valid, "mean": np.zeros(3)})
    with pytest.raises(ValueError, match="var"):
        rms.load_state_dict({**valid, "var": np.ones(3)})
    with pytest.raises(ValueError, match="var"):
        rms.load_state_dict({**valid, "var": np.array([1.0, -1.0])})
    with pytest.raises(ValueError, match="有限"):
        rms.load_state_dict({**valid, "mean": np.array([np.nan, 0.0])})
    with pytest.raises(ValueError, match="count"):
        rms.load_state_dict({**valid, "count": -1.0})
    with pytest.raises(ValueError, match="count"):
        rms.load_state_dict({**valid, "count": float("inf")})
    with pytest.raises(ValueError, match="count"):
        rms.load_state_dict({**valid, "count": True})
    with pytest.raises(ValueError, match="count"):
        rms.load_state_dict({"mean": np.zeros(2), "var": np.ones(2)})

    assert rms.count == 0.0  # 校验失败不修改状态


# ---------------------------------------------------------------------------
# ObsNormWrapper
# ---------------------------------------------------------------------------


def test_wrapper_updates_stats_and_transforms_obs():
    env = SequenceEnv([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    wrapped = ObsNormWrapper(env, clip=5.0, epsilon=1e-4)

    assert isinstance(wrapped.observation_space, spaces.Box)
    assert wrapped.observation_space.shape == (2,)
    assert wrapped.observation_space.dtype == np.float32
    np.testing.assert_allclose(wrapped.observation_space.low, [-5.0, -5.0])
    np.testing.assert_allclose(wrapped.observation_space.high, [5.0, 5.0])

    obs0, info0 = wrapped.reset()
    assert info0 == {"reset": True}
    assert obs0.dtype == np.float32
    # 第一个样本更新后 mean = obs0、var = 0，归一化结果为 0
    np.testing.assert_allclose(obs0, [0.0, 0.0], atol=1e-7)
    assert wrapped.rms.count == 1.0

    obs1, reward, terminated, truncated, info1 = wrapped.step(0)
    assert reward == 1.5
    assert terminated is False and truncated is False
    assert info1 == {"idx": 1}
    # 第二个样本 [3,4] 更新后 mean=[2,3]、var=[1,1]
    assert wrapped.rms.count == 2.0
    np.testing.assert_allclose(wrapped.rms.mean, [2.0, 3.0])
    np.testing.assert_allclose(wrapped.rms.var, [1.0, 1.0])
    expected = (np.array([3.0, 4.0]) - np.array([2.0, 3.0])) / np.sqrt(1.0 + 1e-4)
    assert obs1.dtype == np.float32
    np.testing.assert_allclose(obs1, expected, rtol=1e-6)
    assert wrapped.observation_space.contains(obs1)


def test_wrapper_eval_mode_freezes_stats_and_clips():
    env = SequenceEnv([[0.0, 0.0], [100.0, -100.0]])
    wrapped = ObsNormWrapper(env, clip=2.0, training=False)

    obs_reset, _ = wrapped.reset()
    np.testing.assert_allclose(obs_reset, [0.0, 0.0])
    assert wrapped.rms.count == 0.0

    obs_step, _, _, _, _ = wrapped.step(0)
    assert wrapped.rms.count == 0.0
    np.testing.assert_allclose(obs_step, [2.0, -2.0])  # 裁剪到 [-2, 2]

    ret = wrapped.set_training(True)
    assert ret is wrapped
    obs_train, _, _, _, _ = wrapped.step(0)
    assert wrapped.rms.count == 1.0
    assert wrapped.training is True
    np.testing.assert_allclose(obs_train, [0.0, 0.0], atol=1e-7)


def test_wrapper_no_clip_uses_unbounded_space():
    env = SequenceEnv([[0.0, 0.0], [100.0, -100.0]])
    wrapped = ObsNormWrapper(env, clip=None, training=False)

    assert wrapped.observation_space.low[0] == -np.inf
    assert wrapped.observation_space.high[0] == np.inf
    wrapped.reset()
    obs, _, _, _, _ = wrapped.step(0)
    assert np.all(np.abs(obs) > 10.0)


def test_wrapper_state_restore_matches_frozen_transform():
    train_env = SequenceEnv([[1.0, 2.0], [3.0, 6.0], [5.0, 8.0]])
    w1 = ObsNormWrapper(train_env, clip=5.0)
    w1.reset()
    w1.step(0)
    w1.step(0)
    state = w1.rms.state_dict()
    w1.set_training(False)

    eval_env1 = SequenceEnv([[1.0, 2.0], [3.0, 6.0], [5.0, 8.0]])
    eval_env2 = SequenceEnv([[1.0, 2.0], [3.0, 6.0], [5.0, 8.0]])
    w_eval = ObsNormWrapper(eval_env1, clip=5.0, training=False)
    w_restored = ObsNormWrapper(eval_env2, clip=5.0, training=False)
    w_eval.rms.load_state_dict(state)
    w_restored.rms.load_state_dict(state)

    np.testing.assert_allclose(w_eval.reset()[0], w_restored.reset()[0])
    np.testing.assert_allclose(
        w1.reset()[0], w_restored.reset()[0], atol=1e-7
    )
    step_a = w1.step(0)[0]
    step_b = w_restored.step(0)[0]
    np.testing.assert_allclose(step_a, step_b, rtol=1e-6)


def test_wrapper_rejects_invalid_env_and_arguments():
    class DiscreteObsEnv(gym.Env):
        observation_space = spaces.Discrete(3)
        action_space = spaces.Discrete(2)

    with pytest.raises(TypeError, match="Box"):
        ObsNormWrapper(DiscreteObsEnv())

    env = SequenceEnv([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError):
        ObsNormWrapper(env, clip=0.0)
    with pytest.raises(ValueError):
        ObsNormWrapper(env, clip=-1.0)
    with pytest.raises(ValueError):
        ObsNormWrapper(env, clip=True)
    with pytest.raises(ValueError):
        ObsNormWrapper(env, epsilon=0.0)
