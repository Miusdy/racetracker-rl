"""射线传感器：7 条射线探测赛道左右边界距离（向量化求交）。"""

from __future__ import annotations

import numpy as np

# 默认 7 条射线：相对车头角度（度），负值为右侧、正值为左侧
DEFAULT_RAY_ANGLES_DEG: tuple[float, ...] = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)

# 常用射线数量对应的角度表，与 Background.md「射线数量可通过配置调整」对应
RAY_ANGLE_SETS_DEG: dict[int, tuple[float, ...]] = {
    5: (-60.0, -30.0, 0.0, 30.0, 60.0),
    7: DEFAULT_RAY_ANGLES_DEG,
    11: (-90.0, -72.0, -54.0, -36.0, -18.0, 0.0, 18.0, 36.0, 54.0, 72.0, 90.0),
}


def ray_angles_deg(n_rays: int = 7) -> np.ndarray:
    """按射线数量返回相对车头的角度数组（度）。"""
    if n_rays not in RAY_ANGLE_SETS_DEG:
        raise ValueError(
            f"不支持的射线数量 {n_rays}，可选：{sorted(RAY_ANGLE_SETS_DEG)}"
        )
    return np.asarray(RAY_ANGLE_SETS_DEG[n_rays], dtype=np.float64)


def cast_rays(
    origin: tuple[float, float] | np.ndarray,
    heading: float,
    angles_deg: np.ndarray,
    max_range: float,
    segment_starts: np.ndarray,
    segment_ends: np.ndarray,
) -> np.ndarray:
    """从 ``origin`` 沿 ``heading + angle`` 方向发射若干射线，求与线段集合的最近交点。

    Parameters
    ----------
    origin:
        射线起点（车辆中心），形状 ``(2,)``。
    heading:
        车头方向角（弧度，世界坐标系）。
    angles_deg:
        各射线相对车头的角度（度）。
    max_range:
        最大探测距离；未命中时返回该值。
    segment_starts, segment_ends:
        边界线段起点与终点，形状 ``(S, 2)``。

    Returns
    -------
    np.ndarray
        形状 ``(R,)`` 的 ``float32`` 距离，已截断到 ``[0, max_range]``。
    """
    origin_arr = np.asarray(origin, dtype=np.float64).reshape(2)
    angles = np.asarray(angles_deg, dtype=np.float64)
    if angles.ndim != 1:
        raise ValueError("angles_deg 必须是一维数组")
    seg_a = np.asarray(segment_starts, dtype=np.float64)
    seg_b = np.asarray(segment_ends, dtype=np.float64)
    if seg_a.size == 0 or seg_b.size == 0:
        return np.full(len(angles), float(max_range), dtype=np.float32)
    if seg_a.shape != seg_b.shape or seg_a.ndim != 2 or seg_a.shape[1] != 2:
        raise ValueError("segment_starts / segment_ends 必须是形状 (S, 2) 的数组")
    if max_range <= 0:
        raise ValueError("max_range 必须为正")

    world_angles = heading + np.deg2rad(angles)
    directions = np.column_stack([np.cos(world_angles), np.sin(world_angles)])  # (R, 2)

    # 射线 P = O + t * D, 线段 Q = A + u * (B - A)
    # 叉积求解：t = cross(A - O, s) / cross(D, s)，u = cross(A - O, D) / cross(D, s)
    seg = seg_b - seg_a  # (S, 2)
    rel = seg_a - origin_arr[None, :]  # (S, 2)

    denom = (
        directions[:, 0][:, None] * seg[:, 1][None, :]
        - directions[:, 1][:, None] * seg[:, 0][None, :]
    )  # (R, S)
    parallel = np.abs(denom) < 1e-12
    safe_denom = np.where(parallel, 1.0, denom)

    t_num = rel[:, 0][None, :] * seg[:, 1][None, :] - rel[:, 1][None, :] * seg[:, 0][None, :]
    u_num = rel[:, 0][None, :] * directions[:, 1][:, None] - rel[:, 1][None, :] * directions[:, 0][:, None]

    t = t_num / safe_denom
    u = u_num / safe_denom

    valid = (
        (~parallel)
        & (t >= 0.0)
        & (t <= max_range)
        & (u >= -1e-9)
        & (u <= 1.0 + 1e-9)
    )
    t = np.where(valid, t, np.inf)
    best = np.min(t, axis=1)
    best = np.clip(best, 0.0, max_range)
    best = np.where(np.isfinite(best), best, max_range)
    return best.astype(np.float32)
