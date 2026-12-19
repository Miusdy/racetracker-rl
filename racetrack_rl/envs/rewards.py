"""奖励函数：基础奖励分量 + 可选势能塑形（Potential-based Shaping）。

对应 ``Background.md`` §4.5 的公式::

    r = r_alive + r_forward + r_terminal + r_shape
    Phi(s) = -d(s) / L
    r_shape(s, a, s') = beta * (gamma * Phi(s') - Phi(s))

其中 ``d(s)`` 为沿中心线到终点的剩余距离，``L`` 为赛道总长，``beta in {0, 1}``
为塑形开关。观测布局见 ``Background.md`` §4.2：``n_rays`` 条射线后依次是
``[speed, sin(heading_err), cos(heading_err), d / L, lateral]``，本模块用负索引
读取尾部 5 个分量，因此与射线数量无关。

终止与截断的约定（不得破坏）：

- ``terminated=True``：到达终点或撞墙/出界，属于真正的终止状态，
  ``Phi(s') = 0``，且终点 +goal、撞墙 -crash。
- ``truncated=True``（且未 terminated）：超时截断，不发放终点/撞墙奖励，
  且 **保留真实的 Phi(s')**，让 TD 目标继续 bootstrap。严禁把超时当作终止状态
  并把势能置零，否则会在超时瞬间产生正势能跳变，诱导智能体拖延时间。
- 二者同时为 True 时按 ``terminated`` 处理（优先结算真正的终止状态）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:  # pragma: no cover - 仅用于类型标注，避免导入期强依赖 numpy
    import numpy as np

# 观测尾部 5 个分量的负索引（与射线数无关）。
_SPEED = -5
_HEADING_COS = -3
_REMAINING_DISTANCE = -2

# info 中标识“到达终点”的候选键，兼容尚未冻结的环境契约。
_GOAL_KEYS = ("reached_goal", "is_goal", "success")
_GOAL_OUTCOMES = frozenset({"goal", "success", "reached"})


@dataclass(frozen=True)
class RewardConfig:
    """奖励超参数，默认值来自 ``Background.md`` §4.5。

    ``beta`` 按文档取 ``0``（关闭塑形）或 ``1``（开启塑形）；``gamma`` 必须与
    学习器使用的折扣因子一致，势能塑形才不改变最优策略。
    """

    alive_reward: float = 0.1
    forward_coef: float = 0.5
    goal_reward: float = 100.0
    crash_penalty: float = -10.0
    shaping_beta: float = 1.0
    gamma: float = 0.99

    def __post_init__(self) -> None:
        if self.shaping_beta not in (0.0, 1.0):
            raise ValueError(
                f"shaping_beta 必须为 0 或 1，收到 {self.shaping_beta!r}"
            )
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma 必须在 [0, 1] 内，收到 {self.gamma!r}")
        if self.alive_reward < 0.0:
            raise ValueError(f"alive_reward 不能为负，收到 {self.alive_reward!r}")


class RewardFunction:
    """按 ``RewardFunction`` 接口契约计算奖励，通过构造参数注入 ``RaceEnv``。"""

    def __init__(self, config: Optional[RewardConfig] = None) -> None:
        self.config: RewardConfig = config or RewardConfig()
        # 赛道对象在 reset 时注入，当前公式只用归一化剩余距离（obs[-2]），
        # 保留 track 供后续扩展（例如按赛道长度做校验）。
        self.track: Any = None

    def reset(self, track: Any = None) -> None:
        """每个回合开始时调用，记录当前赛道。"""
        self.track = track

    def compute(
        self,
        obs: Sequence[float] | np.ndarray,
        action: Any,
        next_obs: Sequence[float] | np.ndarray,
        terminated: bool,
        truncated: bool,
        info: Optional[Mapping[str, Any]],
    ) -> Tuple[float, dict[str, float]]:
        """计算一步奖励及各分量。

        Args:
            obs: 当前观测（12 维，``float32`` 语义）。
            action: 本步动作（奖励不直接依赖动作，保留在签名中供扩展）。
            next_obs: 下一观测。
            terminated: 是否真正终止（到达终点或撞墙/出界）。
            truncated: 是否超时截断。
            info: 环境信息字典；到达终点时须含 ``reached_goal=True``（或兼容
                键之一）。函数会把各分量写入 ``info["reward_components"]``。

        Returns:
            ``(reward, components)``；``components`` 含 ``alive``、``forward``、
            ``terminal``、``shaping``、``total`` 五项。
        """
        cfg = self.config
        info_dict = info if isinstance(info, dict) else {}

        goal = _is_goal(info_dict)
        crashed = bool(terminated) and not goal

        # 1) 存活奖励：撞墙终止的当步不计，其余（含正常步、终点步、超时步）都计。
        alive = 0.0 if crashed else cfg.alive_reward

        # 2) 前进奖励：0.5 * (v / v_max) * cos(航向误差)，观测已归一化。
        speed = _clip01(_component(next_obs, _SPEED))
        heading_cos = _clip_unit(_component(next_obs, _HEADING_COS))
        forward = cfg.forward_coef * speed * heading_cos

        # 3) 终止奖励：仅 terminated 生效；超时（truncated）不发放。
        terminal = 0.0
        if terminated:
            terminal = cfg.goal_reward if goal else cfg.crash_penalty

        # 4) 势能塑形：Phi(s) = -d(s)/L。真正终止时 Phi(s') = 0；
        #    超时截断保留真实 Phi(s')，避免正势能跳变。
        phi_s = -_remaining_ratio(obs)
        if terminated:
            phi_next = 0.0
        elif truncated:
            # 超时截断：保留真实 Phi(s')，让 TD 目标继续 bootstrap。
            phi_next = -_remaining_ratio(next_obs)
        else:
            phi_next = -_remaining_ratio(next_obs)
        shaping = cfg.shaping_beta * (cfg.gamma * phi_next - phi_s)

        total = alive + forward + terminal + shaping
        components = {
            "alive": float(alive),
            "forward": float(forward),
            "terminal": float(terminal),
            "shaping": float(shaping),
            "total": float(total),
        }

        # 接口契约要求 info["reward_components"] 包含各分量。
        if isinstance(info, dict):
            info["reward_components"] = dict(components)

        return float(total), components


def _component(obs: Sequence[float] | np.ndarray, index: int) -> float:
    return float(obs[index])


def _clip01(value: float) -> float:
    return min(max(value, 0.0), 1.0)


def _clip_unit(value: float) -> float:
    return min(max(value, -1.0), 1.0)


def _remaining_ratio(obs: Sequence[float] | np.ndarray) -> float:
    return _clip01(_component(obs, _REMAINING_DISTANCE))


def _is_goal(info: Mapping[str, Any]) -> bool:
    for key in _GOAL_KEYS:
        if key in info:
            return bool(info[key])
    outcome = info.get("outcome")
    if outcome is not None:
        return str(outcome).lower() in _GOAL_OUTCOMES
    return False
