"""车辆运动学：运动学自行车模型（kinematic bicycle model）。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


def _wrap_angle(angle: float) -> float:
    """将航向角包裹到 ``[-pi, pi)``。"""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


@dataclass(frozen=True)
class CarConfig:
    """车辆物理与几何参数。

    时间单位为秒、距离单位为世界单位（可视为米）、角度单位为弧度。
    默认参数下满舵最小转弯半径为 ``wheelbase / tan(max_steer) = 2.0``，
    小于全部预设赛道的最小转弯半径（hard 约 4.6），保证所有赛道可通行。
    """

    dt: float = 0.1
    v_max: float = 8.0
    accel_max: float = 6.0
    brake_decel: float = 10.0
    max_steer: float = math.radians(45.0)
    wheelbase: float = 2.0
    radius: float = 0.4

    def __post_init__(self) -> None:
        if self.dt <= 0 or self.v_max <= 0:
            raise ValueError("dt 与 v_max 必须为正")
        if self.accel_max <= 0 or self.brake_decel <= 0:
            raise ValueError("accel_max 与 brake_decel 必须为正")
        if not (0.0 < self.max_steer < math.pi / 2):
            raise ValueError("max_steer 必须在 (0, pi/2) 内")
        if self.wheelbase <= 0 or self.radius <= 0:
            raise ValueError("wheelbase 与 radius 必须为正")

    @property
    def min_turn_radius(self) -> float:
        """满舵时的最小转弯半径。"""
        return self.wheelbase / math.tan(self.max_steer)


@dataclass
class CarState:
    """车辆位姿与速度。"""

    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0  # 航向角（弧度，世界坐标系，x 轴正向为 0，逆时针为正）
    v: float = 0.0  # 纵向速度，范围 [0, v_max]

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.psi, self.v], dtype=np.float32)


@dataclass
class Car:
    """带内部状态的车辆对象；``step`` 接收连续控制量并推进一个时间步。

    控制量约定（见 Background.md 动作空间）：

    * ``steer ∈ [-1, 1]``：负值左转、正值右转、0 直行；
    * ``longitudinal ∈ [-1, 1]``：正值为油门、负值为刹车、0 为滑行。

    每个时间步先更新速度，再按运动学自行车模型更新航向与位置：

    .. math::

        v' = \\mathrm{clip}(v + a\\,\\Delta t,\\ 0,\\ v_{max}), \\quad
        \\psi' = \\psi - \\frac{v'}{L}\\tan(\\delta_{max}\\,u)\\,\\Delta t

    其中 ``a`` 为加速度指令，转向速率与速度成正比（静止时无法转向）。
    """

    config: CarConfig = field(default_factory=CarConfig)
    state: CarState = field(default_factory=CarState)

    @property
    def radius(self) -> float:
        """车辆碰撞圆半径（透传自 ``config``）。"""
        return self.config.radius

    @property
    def v_max(self) -> float:
        """最大速度（透传自 ``config``）。"""
        return self.config.v_max

    def reset(self, x: float = 0.0, y: float = 0.0, psi: float = 0.0, v: float = 0.0) -> CarState:
        """把车辆重置到指定位姿，返回新的状态。"""
        self.state = CarState(
            x=float(x),
            y=float(y),
            psi=_wrap_angle(float(psi)),
            v=float(np.clip(v, 0.0, self.config.v_max)),
        )
        return self.state

    def step(self, steer: float, longitudinal: float) -> CarState:
        """推进一个时间步，返回更新后的状态。"""
        steer = float(np.clip(steer, -1.0, 1.0))
        longitudinal = float(np.clip(longitudinal, -1.0, 1.0))

        cfg = self.config
        st = self.state

        # 1) 纵向动力学：油门加速、刹车减速，速度限制在 [0, v_max]
        if longitudinal >= 0.0:
            accel = longitudinal * cfg.accel_max
        else:
            accel = longitudinal * cfg.brake_decel
        v_next = float(np.clip(st.v + accel * cfg.dt, 0.0, cfg.v_max))

        # 2) 转向：yaw rate 与速度成正比；steer>0 右转（航向角减小）
        yaw_rate = -(v_next / cfg.wheelbase) * math.tan(steer * cfg.max_steer)
        psi_next = _wrap_angle(st.psi + yaw_rate * cfg.dt)

        # 3) 位置积分（用更新后的速度与航向做前向欧拉积分）
        x_next = st.x + v_next * math.cos(psi_next) * cfg.dt
        y_next = st.y + v_next * math.sin(psi_next) * cfg.dt

        self.state = CarState(x=x_next, y=y_next, psi=psi_next, v=v_next)
        return self.state
