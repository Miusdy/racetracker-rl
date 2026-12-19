"""观测归一化：``RunningMeanStd`` 与 Gymnasium ``ObsNormWrapper``。

``RaceEnv`` 的观测已做粗归一化（射线距离除以量程、速度除以 ``v_max`` 等），
但射线距离分布通常偏斜；DQN 训练阶段再用在线均值/方差把观测标准化为零均值、
单位方差并裁剪到 ``[-clip, clip]``，可以稳定网络输入尺度。

约定：
- 训练阶段 ``training=True``（默认）：每次 ``reset`` / ``step`` 的观测先更新
  统计量，再归一化；
- 评估阶段置 ``training=False``：冻结统计量，只用已有均值/方差做变换，
  保证多次评测与不同评测集使用同一变换；
- 输出统一为 ``float32``，``observation_space`` 同步改为
  ``Box(-clip, clip, shape=原 shape, dtype=float32)``。
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class RunningMeanStd:
    """在线更新均值/方差的 Welford 并行算法，支持单样本或批量样本。

    属性 ``mean`` / ``var`` 为 ``float64`` 数组（数值稳定考虑），``count`` 为
    已累计的样本数；``normalize`` 的结果转换为 ``float32``。
    """

    def __init__(
        self, shape: Union[Sequence[int], int] = (), epsilon: float = 1e-4
    ) -> None:
        self.shape: tuple[int, ...] = (
            (shape,) if isinstance(shape, int) else tuple(shape)
        )
        if any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim < 0
            for dim in self.shape
        ):
            raise ValueError(f"shape 必须是非负整数元组，收到 {shape!r}")
        if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or epsilon <= 0:
            raise ValueError(f"epsilon 必须为正数，收到 {epsilon!r}")
        self.epsilon: float = float(epsilon)
        self.mean: np.ndarray = np.zeros(self.shape, dtype=np.float64)
        self.var: np.ndarray = np.ones(self.shape, dtype=np.float64)
        self.count: float = 0.0

    def update(self, values: Any) -> None:
        """用单样本或一批样本更新统计量。

        接受形状为 ``shape`` 的单样本，或尾部形状为 ``shape`` 的批量样本；
        形状不匹配时抛 ``ValueError``。
        """
        arr = np.asarray(values, dtype=np.float64)
        target = self.mean.shape
        if arr.shape == target:
            batch = arr.reshape((1,) + target)
        elif (
            arr.ndim >= len(target)
            and arr.shape[arr.ndim - len(target) :] == target
        ):
            batch = arr.reshape((-1,) + target)
        else:
            raise ValueError(
                f"values 形状 {arr.shape} 与统计形状 {target} 不兼容"
            )
        batch_count = float(batch.shape[0])
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)

        total = self.count + batch_count
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (batch_count / total)
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + delta ** 2 * (self.count * batch_count / total)
        )
        self.mean = np.asarray(new_mean, dtype=np.float64)
        self.var = np.asarray(m2 / total, dtype=np.float64)
        self.count = total

    def normalize(
        self, values: Any, clip: Optional[float] = 10.0
    ) -> np.ndarray:
        """按当前统计量标准化为 ``float32``，可选裁剪到 ``[-clip, clip]``。"""
        if clip is not None:
            if isinstance(clip, bool) or not isinstance(clip, (int, float)) or clip <= 0:
                raise ValueError(f"clip 必须为正数或 None，收到 {clip!r}")
        arr = np.asarray(values, dtype=np.float64)
        out = (arr - self.mean) / np.sqrt(self.var + self.epsilon)
        if clip is not None:
            out = np.clip(out, -float(clip), float(clip))
        return out.astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        """返回统计量副本，用于随 checkpoint 一起保存。"""
        return {
            "count": float(self.count),
            "mean": self.mean.copy(),
            "var": self.var.copy(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """从 ``state_dict`` 恢复统计量，并校验形状与取值。"""
        for key in ("count", "mean", "var"):
            if key not in state:
                raise ValueError(f"state 缺少字段 {key!r}")
        mean = np.asarray(state["mean"], dtype=np.float64)
        var = np.asarray(state["var"], dtype=np.float64)
        if mean.shape != self.mean.shape:
            raise ValueError(
                f"mean 形状 {mean.shape} 与统计形状 {self.mean.shape} 不一致"
            )
        if var.shape != self.var.shape:
            raise ValueError(
                f"var 形状 {var.shape} 与统计形状 {self.var.shape} 不一致"
            )
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(var)):
            raise ValueError("mean/var 必须为有限数值")
        if np.any(var < 0.0):
            raise ValueError("var 不能为负")
        count = state["count"]
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, float, np.integer, np.floating))
            or not np.isfinite(float(count))
            or float(count) < 0.0
        ):
            raise ValueError(f"count 必须为非负有限数值，收到 {count!r}")
        self.count = float(count)
        self.mean = mean.astype(np.float64, copy=True)
        self.var = var.astype(np.float64, copy=True)


class ObsNormWrapper(gym.Wrapper):
    """Gymnasium 观测归一化包装器。

    Args:
        env: 被包装的环境，要求 ``observation_space`` 为 ``Box``。
        clip: 归一化后的裁剪阈值；``None`` 表示不裁剪（观测空间无界）。
        epsilon: 加在方差上的数值稳定项。
        training: 是否更新统计量；评估时置 ``False`` 冻结统计量。
    """

    def __init__(
        self,
        env: gym.Env,
        clip: Optional[float] = 10.0,
        epsilon: float = 1e-4,
        training: bool = True,
    ) -> None:
        super().__init__(env)
        obs_space = env.observation_space
        if not isinstance(obs_space, spaces.Box):
            raise TypeError(
                "ObsNormWrapper 仅支持 Box 观测空间，收到 "
                f"{type(obs_space).__name__}"
            )
        if clip is not None and (
            isinstance(clip, bool)
            or not isinstance(clip, (int, float))
            or clip <= 0
        ):
            raise ValueError(f"clip 必须为正数或 None，收到 {clip!r}")

        self.clip: Optional[float] = None if clip is None else float(clip)
        self.training: bool = bool(training)
        self.rms = RunningMeanStd(shape=obs_space.shape, epsilon=epsilon)
        if self.clip is None:
            low, high = -np.inf, np.inf
        else:
            low, high = -self.clip, self.clip
        self.observation_space = spaces.Box(
            low=low, high=high, shape=obs_space.shape, dtype=np.float32
        )

    def set_training(self, training: bool) -> "ObsNormWrapper":
        """切换是否更新统计量，返回自身便于链式调用。"""
        self.training = bool(training)
        return self

    def _normalize(self, obs: Any) -> np.ndarray:
        if self.training:
            self.rms.update(obs)
        return self.rms.normalize(obs, clip=self.clip)

    def reset(self, **kwargs: Any) -> Tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        return self._normalize(obs), info

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._normalize(obs), reward, terminated, truncated, info
