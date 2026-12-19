"""赛道几何单测：样条、重采样、边界、投影与预设赛道。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from racetrack_rl.envs.car import CarConfig
from racetrack_rl.envs.track import (
    TRACK_SPECS,
    Track,
    available_tracks,
    catmull_rom_spline,
    make_track,
    polyline_arclength,
    resample_polyline,
    wrap_angle,
)


def test_wrap_angle_range() -> None:
    assert wrap_angle(0.0) == pytest.approx(0.0)
    assert wrap_angle(math.pi) == pytest.approx(-math.pi)
    assert wrap_angle(-math.pi) == pytest.approx(-math.pi)
    assert wrap_angle(3 * math.pi) == pytest.approx(-math.pi)
    assert wrap_angle(math.pi + 0.1) == pytest.approx(-math.pi + 0.1)
    for value in np.linspace(-10, 10, 50):
        assert -math.pi <= wrap_angle(float(value)) < math.pi


def test_catmull_rom_passes_through_control_points() -> None:
    ctrl = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 5.0], [30.0, 0.0]])
    dense = catmull_rom_spline(ctrl, samples_per_segment=16)
    assert dense.shape[1] == 2
    assert len(dense) == (len(ctrl) - 1) * 16 + 1
    assert np.allclose(dense[0], ctrl[0])
    assert np.allclose(dense[-1], ctrl[-1])
    # 每个内部采样点（段起点）都应精确落在对应控制点上
    for i in range(1, len(ctrl) - 1):
        assert np.allclose(dense[i * 16], ctrl[i], atol=1e-9)


def test_catmull_rom_validation() -> None:
    with pytest.raises(ValueError):
        catmull_rom_spline(np.array([[0.0, 0.0]]))
    with pytest.raises(ValueError):
        catmull_rom_spline(np.array([[0.0, 0.0], [1.0, 0.0]]), samples_per_segment=1)


def test_resample_equal_arc_length() -> None:
    pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    out = resample_polyline(pts, spacing=2.0)
    s, total = polyline_arclength(out)
    assert total == pytest.approx(20.0, abs=1e-9)
    steps = np.diff(s)
    assert np.allclose(steps, 2.0, atol=1e-9)
    assert np.allclose(out[0], pts[0])
    assert np.allclose(out[-1], pts[-1])


def test_straight_track_basic() -> None:
    track = make_track("straight")
    assert track.name == "straight"
    assert track.difficulty == "straight"
    assert track.length == pytest.approx(80.0, abs=1e-3)
    assert np.allclose(track.start_position, [0.0, 0.0], atol=1e-9)
    assert np.allclose(track.goal_position, [80.0, 0.0], atol=1e-9)
    # 直道边界与中心线平行、距离为半宽
    assert np.allclose(track.left_boundary[:, 1], 3.0, atol=1e-9)
    assert np.allclose(track.right_boundary[:, 1], -3.0, atol=1e-9)
    assert np.allclose(track.left_boundary[:, 0], track.centerline[:, 0], atol=1e-9)
    assert np.allclose(track.left_boundary[:, 0], track.right_boundary[:, 0], atol=1e-9)
    # 等弧长重采样
    ds = np.diff(track.s)
    assert np.allclose(ds, track.spacing, atol=1e-6)
    assert track.s[0] == 0.0
    assert track.s[-1] == pytest.approx(track.length)
    assert track.start_heading == pytest.approx(0.0)
    assert isinstance(track.boundary_a, np.ndarray)
    assert track.boundary_a.shape[0] == 2 * (track.n_points - 1)


@pytest.mark.parametrize("track_id", available_tracks())
def test_preset_track_geometry_invariants(track_id: str) -> None:
    track = make_track(track_id)
    assert track.n_points >= 50
    assert track.length > 50.0
    assert track.s[0] == 0.0
    assert track.s[-1] == pytest.approx(track.length)
    assert np.all(np.diff(track.s) > 0)
    # 边界到中心线的逐点距离等于半宽
    left_dist = np.linalg.norm(track.left_boundary - track.centerline, axis=1)
    right_dist = np.linalg.norm(track.right_boundary - track.centerline, axis=1)
    assert np.allclose(left_dist, track.half_width, atol=1e-9)
    assert np.allclose(right_dist, track.half_width, atol=1e-9)
    # 切向量与法向量均为单位向量且互相垂直
    assert np.allclose(np.linalg.norm(track.tangents, axis=1), 1.0, atol=1e-9)
    assert np.allclose(np.linalg.norm(track.normals, axis=1), 1.0, atol=1e-9)
    assert np.allclose(np.sum(track.tangents * track.normals, axis=1), 0.0, atol=1e-9)
    # 首尾与控制点一致
    spec = TRACK_SPECS[track_id]
    assert np.allclose(track.start_position, spec.control_points[0], atol=1e-6)
    assert np.allclose(track.goal_position, spec.control_points[-1], atol=1e-6)


@pytest.mark.parametrize("track_id", ["easy", "medium", "hard"])
def test_preset_tracks_are_simple_open_curves(track_id: str) -> None:
    """预设赛道不得自交，且所有弯道曲率半径大于车辆最小转弯半径，保证可通行。"""
    track = make_track(track_id)
    a = track.centerline[:-1]
    b = track.centerline[1:]
    for i in range(0, len(a) - 2):
        p = a[i]
        r = b[i] - a[i]
        q = a[i + 2 :]
        s = b[i + 2 :] - q
        denom = r[0] * s[:, 1] - r[1] * s[:, 0]
        qp = q - p
        safe = np.where(np.abs(denom) < 1e-12, np.nan, denom)
        t = (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / safe
        u = (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / safe
        hits = (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        assert not np.any(hits), f"{track_id} 存在自交（线段 {i}）"
    car = CarConfig()
    assert track.min_turn_radius() > car.min_turn_radius + 1.0


def test_difficulty_ordering_by_curvature() -> None:
    radii = {tid: make_track(tid).min_turn_radius() for tid in available_tracks()}
    assert radii["straight"] == math.inf
    assert math.isfinite(radii["easy"])
    assert radii["hard"] < radii["medium"] < radii["easy"]
    # 预设设计目标：easy 缓弯（半径 > 9）、medium S 弯（< 8）、hard 急弯（< 5.5）
    assert radii["easy"] > 9.0
    assert radii["medium"] < 8.0
    assert radii["hard"] < 5.5


def test_unknown_track_and_width_override() -> None:
    with pytest.raises(KeyError):
        make_track("does-not-exist")
    track = make_track("straight", width=8.0)
    assert track.width == pytest.approx(8.0)
    assert track.half_width == pytest.approx(4.0)
    assert np.allclose(track.left_boundary[:, 1], 4.0, atol=1e-9)
    with pytest.raises(ValueError):
        Track.from_control_points([(0, 0), (10, 0)], width=0.0)


def test_project_centerline_and_lateral_sign() -> None:
    track = make_track("straight")
    proj = track.project(20.0, 0.0)
    assert proj.s == pytest.approx(20.0, abs=1e-6)
    assert proj.lateral == pytest.approx(0.0, abs=1e-9)
    assert proj.remaining == pytest.approx(60.0, abs=1e-6)
    assert proj.tangent_angle == pytest.approx(0.0, abs=1e-9)
    assert proj.overshoot == 0.0

    left = track.project(20.0, 2.0)
    right = track.project(20.0, -2.0)
    assert left.lateral == pytest.approx(2.0, abs=1e-9)  # 左侧为正
    assert right.lateral == pytest.approx(-2.0, abs=1e-9)
    assert left.s == pytest.approx(right.s, abs=1e-9)


def test_project_end_caps() -> None:
    track = make_track("straight")
    behind = track.project(-1.5, 0.0)
    assert behind.s == pytest.approx(0.0)
    assert behind.remaining == pytest.approx(track.length)
    assert behind.overshoot == pytest.approx(1.5, abs=1e-6)
    assert behind.lateral == pytest.approx(0.0, abs=1e-9)

    past = track.project(82.0, 0.5)
    assert past.s == pytest.approx(track.length)
    assert past.remaining == pytest.approx(0.0)
    assert past.overshoot == pytest.approx(2.0, abs=1e-6)
    assert past.lateral == pytest.approx(0.5, abs=1e-6)


def test_project_local_window_matches_global() -> None:
    track = make_track("medium")
    rng = np.random.default_rng(0)
    for idx in range(5, track.n_points - 5, 37):
        base = track.centerline[idx]
        normal = track.normals[idx]
        tangent = track.tangents[idx]
        point = base + normal * rng.uniform(-2.0, 2.0) + tangent * rng.uniform(-0.5, 0.5)
        global_proj = track.project(float(point[0]), float(point[1]))
        local_proj = track.project(
            float(point[0]), float(point[1]), hint=global_proj.index, window=5
        )
        assert local_proj.index == global_proj.index
        assert local_proj.s == pytest.approx(global_proj.s, abs=1e-9)
        assert local_proj.lateral == pytest.approx(global_proj.lateral, abs=1e-9)
        assert local_proj.remaining == pytest.approx(global_proj.remaining, abs=1e-9)


def test_local_boundary_segments_match_full_boundary() -> None:
    track = make_track("easy")
    a, b = track.local_boundary_segments(0, window=track.n_points)
    assert np.allclose(a, track.boundary_a)
    assert np.allclose(b, track.boundary_b)
    # 局部窗口必须位于全量边界之内
    a_local, b_local = track.local_boundary_segments(10, window=3)
    assert len(a_local) == 2 * 7
    assert len(b_local) == 2 * 7
    assert np.allclose(a_local[:7], track.boundary_a[7:14])
    assert np.allclose(a_local[7:], track.boundary_a[track.n_points - 1 + 7 : track.n_points - 1 + 14])
