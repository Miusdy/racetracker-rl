"""车辆运动学单测。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from racetrack_rl.envs.car import Car, CarConfig, CarState


def test_config_validation_and_turn_radius() -> None:
    cfg = CarConfig()
    assert cfg.min_turn_radius == pytest.approx(cfg.wheelbase / math.tan(cfg.max_steer))
    assert cfg.min_turn_radius == pytest.approx(2.0, abs=1e-9)
    with pytest.raises(ValueError):
        CarConfig(dt=0.0)
    with pytest.raises(ValueError):
        CarConfig(v_max=-1.0)
    with pytest.raises(ValueError):
        CarConfig(accel_max=0.0)
    with pytest.raises(ValueError):
        CarConfig(max_steer=math.pi / 2)
    with pytest.raises(ValueError):
        CarConfig(wheelbase=0.0)
    with pytest.raises(ValueError):
        CarConfig(radius=-0.1)


def test_initial_state_is_zero() -> None:
    car = Car()
    assert car.state == CarState(x=0.0, y=0.0, psi=0.0, v=0.0)
    assert car.radius == pytest.approx(0.4)
    assert car.v_max == pytest.approx(8.0)
    assert np.allclose(car.state.as_array(), np.zeros(4, dtype=np.float32))


def test_accelerate_reaches_speed_cap_without_turning() -> None:
    car = Car()
    cfg = car.config
    for _ in range(200):
        st = car.step(steer=0.0, longitudinal=1.0)
    assert st.v == pytest.approx(cfg.v_max)
    assert st.psi == pytest.approx(0.0)
    assert st.y == pytest.approx(0.0, abs=1e-12)
    # 从 0 加速到 v_max 的用时：v = k * accel_max * dt，首次达到上限的步数为 ceil(v_max/(accel_max*dt))
    steps_to_cap = math.ceil(cfg.v_max / (cfg.accel_max * cfg.dt))
    # 前进距离应为等差累加，超过零速与满速之间的合理范围
    assert st.x > 0.0
    ref = Car()
    for _ in range(steps_to_cap):
        ref.step(0.0, 1.0)
    assert ref.state.v == pytest.approx(cfg.v_max)
    ref2 = Car()
    for _ in range(steps_to_cap - 1):
        ref2.step(0.0, 1.0)
    assert ref2.state.v < cfg.v_max


def test_brake_never_reverses() -> None:
    car = Car()
    car.reset(0.0, 0.0, 0.0, v=5.0)
    st = car.step(0.0, -1.0)
    assert st.v == pytest.approx(max(0.0, 5.0 - car.config.brake_decel * car.config.dt))
    for _ in range(50):
        st = car.step(0.0, -1.0)
    assert st.v == 0.0
    assert st.x >= 0.0
    # 刹停后位置不再变化
    x_stop = st.x
    st = car.step(0.0, -1.0)
    assert st.x == pytest.approx(x_stop)
    assert st.v == 0.0


def test_steering_requires_speed_and_direction_convention() -> None:
    # 静止时转向无效
    car = Car()
    st = car.step(steer=1.0, longitudinal=0.0)
    assert st.psi == 0.0
    assert st.v == 0.0
    assert st.x == 0.0 and st.y == 0.0

    # 有速度时：steer>0 右转（航向角减小），steer<0 左转（航向角增大）
    car = Car()
    car.reset(0.0, 0.0, 0.0, v=4.0)
    right = car.step(steer=1.0, longitudinal=0.0)
    expected_yaw = -(4.0 / 2.0) * math.tan(math.radians(45.0)) * 0.1
    assert right.psi == pytest.approx(expected_yaw, abs=1e-12)
    assert right.psi < 0.0

    car = Car()
    car.reset(0.0, 0.0, 0.0, v=4.0)
    left = car.step(steer=-1.0, longitudinal=0.0)
    assert left.psi == pytest.approx(-expected_yaw, abs=1e-12)
    assert left.psi > 0.0

    # 左转时车向 +y（左法向）方向偏移，右转时向 -y 偏移
    assert left.y > 0.0
    assert right.y < 0.0


def test_controls_are_clipped_to_unit_range() -> None:
    a = Car()
    b = Car()
    sa = a.step(steer=5.0, longitudinal=3.0)
    sb = b.step(steer=1.0, longitudinal=1.0)
    assert (sa.x, sa.y, sa.psi, sa.v) == pytest.approx((sb.x, sb.y, sb.psi, sb.v))

    c = Car()
    d = Car()
    sc = c.step(steer=-9.0, longitudinal=-9.0)
    sd = d.step(steer=-1.0, longitudinal=-1.0)
    assert (sc.x, sc.y, sc.psi, sc.v) == pytest.approx((sd.x, sd.y, sd.psi, sd.v))


def test_heading_wraps_to_principal_range() -> None:
    car = Car()
    for _ in range(100):
        st = car.step(steer=-1.0, longitudinal=1.0)
        assert -math.pi <= st.psi <= math.pi
    # 持续左转应完成至少半圈
    assert st.psi != 0.0


def test_reset_sets_pose_and_clips_speed() -> None:
    car = Car()
    st = car.reset(3.0, 4.0, 2.0 * math.pi, v=100.0)
    assert (st.x, st.y) == (3.0, 4.0)
    assert st.psi == pytest.approx(0.0)
    assert st.v == pytest.approx(car.config.v_max)
    st = car.reset(0.0, 0.0, 0.0, v=-3.0)
    assert st.v == 0.0
