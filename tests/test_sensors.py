"""射线传感器单测：角度表与射线-线段求交。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from racetrack_rl.envs.sensors import (
    DEFAULT_RAY_ANGLES_DEG,
    RAY_ANGLE_SETS_DEG,
    cast_rays,
    ray_angles_deg,
)
from racetrack_rl.envs.track import make_track


def test_ray_angle_sets() -> None:
    assert tuple(ray_angles_deg(7)) == DEFAULT_RAY_ANGLES_DEG
    assert len(DEFAULT_RAY_ANGLES_DEG) == 7
    assert list(DEFAULT_RAY_ANGLES_DEG) == [-90, -60, -30, 0, 30, 60, 90]
    np.testing.assert_allclose(ray_angles_deg(11), np.linspace(-90, 90, 11))
    assert ray_angles_deg(5).shape == (5,)
    assert set(RAY_ANGLE_SETS_DEG) == {5, 7, 11}
    with pytest.raises(ValueError):
        ray_angles_deg(6)


@pytest.fixture(scope="module")
def straight():
    return make_track("straight")


def test_cast_rays_expected_distances_on_straight(straight) -> None:
    """在直道中心 (10, 0) 面朝 +x：各射线应命中 y=±3 的边界。"""
    origin = (10.0, 0.0)
    heading = 0.0
    angles = ray_angles_deg(7)
    dists = cast_rays(
        origin, heading, angles, 12.0, straight.boundary_a, straight.boundary_b
    )
    expected = np.array(
        [3.0, 3.0 / math.sin(math.radians(60)), 3.0 / math.sin(math.radians(30)), 12.0,
         3.0 / math.sin(math.radians(30)), 3.0 / math.sin(math.radians(60)), 3.0],
        dtype=np.float32,
    )
    assert dists.dtype == np.float32
    assert dists.shape == (7,)
    np.testing.assert_allclose(dists, expected, atol=1e-4)
    # 正前射线与边界平行，不会命中
    assert dists[3] == pytest.approx(12.0)


def test_cast_rays_heading_rotation(straight) -> None:
    """车头朝 +y 时，正前射线应命中左边界（y=3），相隔 3.0。"""
    dists = cast_rays(
        (10.0, 0.0), math.pi / 2, ray_angles_deg(7), 12.0,
        straight.boundary_a, straight.boundary_b,
    )
    assert dists[3] == pytest.approx(3.0, abs=1e-4)  # 相对角度 0° -> 世界 +y
    # 相对 ±90° 的射线此时与边界平行，不命中
    assert dists[0] == pytest.approx(12.0)
    assert dists[6] == pytest.approx(12.0)
    # 相对 ±30° 的射线斜向命中
    np.testing.assert_allclose(
        dists[4], 3.0 / math.cos(math.radians(30)), atol=1e-4
    )


def test_cast_rays_origin_offset(straight) -> None:
    """车辆偏离中心 1.5 时，左右与斜向距离按几何关系变化。"""
    dists = cast_rays(
        (10.0, 1.5), 0.0, ray_angles_deg(7), 12.0,
        straight.boundary_a, straight.boundary_b,
    )
    assert dists[6] == pytest.approx(1.5, abs=1e-4)  # 左 90°
    assert dists[0] == pytest.approx(4.5, abs=1e-4)  # 右 90°
    assert dists[5] == pytest.approx(1.5 / math.sin(math.radians(60)), abs=1e-4)
    assert dists[4] == pytest.approx(1.5 / math.sin(math.radians(30)), abs=1e-4)  # 3.0
    assert dists[2] == pytest.approx(4.5 / math.sin(math.radians(30)), abs=1e-4)  # 9.0
    assert dists[1] == pytest.approx(4.5 / math.sin(math.radians(60)), abs=1e-4)  # 5.196
    assert dists[1] < 12.0


def test_cast_rays_clipping_and_miss(straight) -> None:
    # 远离赛道且背向边界：全部未命中 -> max_range
    angles = ray_angles_deg(7)
    dists = cast_rays(
        (40.0, 50.0), 0.0, angles, 12.0, straight.boundary_a, straight.boundary_b
    )
    assert np.all(dists == pytest.approx(12.0))
    # 超过最大量程的命中截断到 max_range
    dists_small = cast_rays(
        (10.0, 0.0), 0.0, np.array([90.0]),
        1.0, straight.boundary_a, straight.boundary_b,
    )
    assert dists_small[0] == pytest.approx(1.0)


def test_cast_rays_empty_segments_and_validation(straight) -> None:
    empty = np.zeros((0, 2))
    out = cast_rays((0.0, 0.0), 0.0, ray_angles_deg(7), 5.0, empty, empty)
    assert out.shape == (7,) and np.all(out == 5.0)
    with pytest.raises(ValueError):
        cast_rays((0, 0), 0.0, ray_angles_deg(7), 0.0,
                  straight.boundary_a, straight.boundary_b)
    with pytest.raises(ValueError):
        cast_rays((0, 0), 0.0, np.array([[0.0, 1.0]]), 5.0,
                  straight.boundary_a, straight.boundary_b)
    with pytest.raises(ValueError):
        cast_rays((0, 0), 0.0, ray_angles_deg(7), 5.0,
                  straight.boundary_a[:3], straight.boundary_b[:5])


def test_cast_rays_on_curved_track_returns_finite_in_range() -> None:
    track = make_track("medium")
    rng = np.random.default_rng(1)
    for idx in range(10, track.n_points - 10, 53):
        origin = track.centerline[idx]
        heading = math.atan2(track.tangents[idx, 1], track.tangents[idx, 0])
        dists = cast_rays(
            origin, heading, ray_angles_deg(7), 12.0, track.boundary_a, track.boundary_b
        )
        assert dists.shape == (7,)
        assert np.all(np.isfinite(dists))
        assert np.all(dists >= 0.0) and np.all(dists <= 12.0 + 1e-5)
        # 中心线上的车左右两侧至少各有一条侧向射线能探到边界
        assert dists[0] <= track.half_width + 0.05
        assert dists[6] <= track.half_width + 0.05
