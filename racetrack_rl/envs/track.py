"""赛道几何：中心线生成、边界构建与投影查询。

设计要点（详见 ``docs/env_design.md``）：

* 赛道是一条**开放折线走廊**：中心线由控制点经向心 Catmull-Rom 样条生成，
  再按等弧长重采样；左右边界是中心线沿法向偏移 ``±width / 2`` 的折线。
* 世界坐标系与数学坐标系一致（x 向右、y 向上），单位可视为“米”。
* 所有几何查询均基于 numpy 向量化，供 ``RaceEnv`` 每步调用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

PointLike = Sequence[float]


def wrap_angle(angle: float) -> float:
    """将角度包裹到 ``[-pi, pi)``。"""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


# ---------------------------------------------------------------------------
# 样条与重采样
# ---------------------------------------------------------------------------


def catmull_rom_spline(
    control_points: np.ndarray | Sequence[PointLike],
    samples_per_segment: int = 24,
    alpha: float = 0.5,
) -> np.ndarray:
    """对控制点做向心（centripetal）Catmull-Rom 样条插值。

    Parameters
    ----------
    control_points:
        形状 ``(n, 2)`` 的折线控制点，``n >= 2``。
    samples_per_segment:
        每段曲线（相邻控制点之间）的采样点数。
    alpha:
        参数化指数；``0.5`` 为向心参数化，能避免尖点与自交。

    Returns
    -------
    np.ndarray
        形状 ``(m, 2)`` 的稠密折线，包含首尾控制点。
    """
    pts = np.asarray(control_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("control_points 必须是形状 (n, 2) 的序列")
    if len(pts) < 2:
        raise ValueError("至少需要 2 个控制点")
    if samples_per_segment < 2:
        raise ValueError("samples_per_segment 至少为 2")

    # 端点外推：在两端各补一个镜像虚拟控制点，使首尾曲线自然延伸
    first = 2.0 * pts[0] - pts[1]
    last = 2.0 * pts[-1] - pts[-2]
    padded = np.vstack([first, pts, last])  # (n + 2, 2)

    chunks: list[np.ndarray] = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]

        # 向心参数化下的节点间隔（alpha=0.5 时即欧氏距离的平方根）
        d01 = float(np.linalg.norm(p1 - p0)) ** alpha
        d12 = float(np.linalg.norm(p2 - p1)) ** alpha
        d23 = float(np.linalg.norm(p3 - p2)) ** alpha
        # 防止重合控制点导致零间隔
        t0 = 0.0
        t1 = t0 + max(d01, 1e-6)
        t2 = t1 + max(d12, 1e-6)
        t3 = t2 + max(d23, 1e-6)

        ts = np.linspace(t1, t2, samples_per_segment, endpoint=False)
        # Barry-Goldman 递归形式，对 t 向量化
        a1 = ((t1 - ts)[:, None] * p0 + (ts - t0)[:, None] * p1) / (t1 - t0)
        a2 = ((t2 - ts)[:, None] * p1 + (ts - t1)[:, None] * p2) / (t2 - t1)
        a3 = ((t3 - ts)[:, None] * p2 + (ts - t2)[:, None] * p3) / (t3 - t2)

        b1 = ((t2 - ts)[:, None] * a1 + (ts - t0)[:, None] * a2) / (t2 - t0)
        b2 = ((t3 - ts)[:, None] * a2 + (ts - t1)[:, None] * a3) / (t3 - t1)

        c = ((t2 - ts)[:, None] * b1 + (ts - t1)[:, None] * b2) / (t2 - t1)
        chunks.append(c)

    chunks.append(pts[-1][None, :])
    return np.vstack(chunks)


def polyline_arclength(points: np.ndarray) -> tuple[np.ndarray, float]:
    """返回折线各顶点的累计弧长（形状 ``(n,)``）与总长。"""
    pts = np.asarray(points, dtype=np.float64)
    deltas = np.diff(pts, axis=0)
    seg_len = np.hypot(deltas[:, 0], deltas[:, 1])
    s = np.concatenate([[0.0], np.cumsum(seg_len)])
    return s, float(s[-1])


def resample_polyline(points: np.ndarray, spacing: float, *, keep_end: bool = True) -> np.ndarray:
    """按等弧长间距 ``spacing`` 对折线重新采样。

    Parameters
    ----------
    points:
        输入折线，形状 ``(n, 2)``。
    spacing:
        相邻采样点之间的弧长间距（> 0）。
    keep_end:
        是否保证最后一个采样点恰好落在折线终点。
    """
    pts = np.asarray(points, dtype=np.float64)
    if spacing <= 0:
        raise ValueError("spacing 必须为正数")
    s, total = polyline_arclength(pts)
    if total <= 0:
        raise ValueError("折线长度必须为正")
    n_seg = max(1, int(math.ceil(total / spacing)))
    targets = np.linspace(0.0, total, n_seg + 1)
    if not keep_end:
        targets = targets[:-1]

    x = np.interp(targets, s, pts[:, 0])
    y = np.interp(targets, s, pts[:, 1])
    out = np.column_stack([x, y])
    out[0] = pts[0]
    if keep_end:
        out[-1] = pts[-1]
    return out


# ---------------------------------------------------------------------------
# 赛道投影结果
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackProjection:
    """车辆位置在赛道上的投影结果。

    Attributes
    ----------
    index:
        最近中心线段的起始顶点下标（``0 <= index < len(centerline) - 1``）。
    s:
        投影点沿中心线的弧长坐标，范围 ``[0, length]``。
    lateral:
        带符号横向偏移；车辆位于中心线左侧为正、右侧为负。
    remaining:
        沿中心线到终点的剩余距离 ``length - s``。
    tangent_angle:
        投影点处中心线切向的方向角（弧度，世界坐标系）。
    overshoot:
        超出赛道首端（起点之后）或末端（终点之后）的纵向距离；走廊内部为 0。
    """

    index: int
    s: float
    lateral: float
    remaining: float
    tangent_angle: float
    overshoot: float


# ---------------------------------------------------------------------------
# 赛道对象
# ---------------------------------------------------------------------------


@dataclass
class Track:
    """由中心线、宽度与等弧长重采样参数唯一确定的赛道。

    一般通过 :meth:`from_control_points` 或 :func:`make_track` 构造，不建议手写
    数组初始化。
    """

    name: str
    centerline: np.ndarray  # (N, 2) float64
    width: float
    s: np.ndarray  # (N,) 每个顶点的累计弧长
    tangents: np.ndarray  # (N, 2) 单位切向量
    normals: np.ndarray  # (N, 2) 单位左法向量
    left_boundary: np.ndarray  # (N, 2)
    right_boundary: np.ndarray  # (N, 2)
    length: float
    spacing: float
    difficulty: str = "custom"

    # 预计算边界线段，供传感器求交直接使用（左边界在前，右边界在后）
    boundary_a: np.ndarray | None = None
    boundary_b: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ValueError("赛道宽度必须为正")
        if self.centerline.ndim != 2 or self.centerline.shape[1] != 2 or len(self.centerline) < 2:
            raise ValueError("centerline 必须是形状 (N, 2) 且 N >= 2 的数组")
        self.centerline = np.asarray(self.centerline, dtype=np.float64)
        self.s = np.asarray(self.s, dtype=np.float64)
        self.tangents = np.asarray(self.tangents, dtype=np.float64)
        self.normals = np.asarray(self.normals, dtype=np.float64)
        self.left_boundary = np.asarray(self.left_boundary, dtype=np.float64)
        self.right_boundary = np.asarray(self.right_boundary, dtype=np.float64)
        self.name = str(self.name)

        if self.boundary_a is None or self.boundary_b is None:
            self.boundary_a = np.concatenate(
                [self.left_boundary[:-1], self.right_boundary[:-1]], axis=0
            )
            self.boundary_b = np.concatenate(
                [self.left_boundary[1:], self.right_boundary[1:]], axis=0
            )

    # ---- 构造 ---------------------------------------------------------

    @classmethod
    def from_control_points(
        cls,
        control_points: np.ndarray | Sequence[PointLike],
        width: float = 6.0,
        *,
        name: str = "custom",
        spacing: float = 0.25,
        samples_per_segment: int = 24,
        difficulty: str = "custom",
    ) -> "Track":
        """由控制点生成赛道：Catmull-Rom 插值 → 等弧长重采样 → 构造边界。"""
        dense = catmull_rom_spline(control_points, samples_per_segment=samples_per_segment)
        centerline = resample_polyline(dense, spacing)
        # 弧长可能因重采样产生微小误差，以实际折线长度为准
        s, length = polyline_arclength(centerline)
        tangents = _polyline_tangents(centerline, s)
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])  # 左法向
        half = width / 2.0
        left = centerline + normals * half
        right = centerline - normals * half
        return cls(
            name=name,
            centerline=centerline,
            width=float(width),
            s=s,
            tangents=tangents,
            normals=normals,
            left_boundary=left,
            right_boundary=right,
            length=length,
            spacing=float(spacing),
            difficulty=difficulty,
        )

    # ---- 基本属性 -----------------------------------------------------

    @property
    def half_width(self) -> float:
        return self.width / 2.0

    @property
    def n_points(self) -> int:
        return len(self.centerline)

    @property
    def start_position(self) -> np.ndarray:
        return self.centerline[0].copy()

    @property
    def goal_position(self) -> np.ndarray:
        return self.centerline[-1].copy()

    @property
    def start_heading(self) -> float:
        return float(math.atan2(self.tangents[0, 1], self.tangents[0, 0]))

    @property
    def goal_heading(self) -> float:
        return float(math.atan2(self.tangents[-1, 1], self.tangents[-1, 0]))

    # ---- 投影查询 -----------------------------------------------------

    def project(
        self,
        x: float,
        y: float,
        *,
        hint: int | None = None,
        window: int | None = None,
    ) -> TrackProjection:
        """把世界坐标点投影到中心线上。

        Parameters
        ----------
        x, y:
            待查询的世界坐标。
        hint, window:
            若给出 ``hint``（上一次的线段下标）与 ``window``，只在该下标附近
            ``±window`` 条线段内搜索，用于每步的快速局部查询；否则全局搜索。
        """
        point = np.array([float(x), float(y)], dtype=np.float64)
        a_all = self.centerline[:-1]
        b_all = self.centerline[1:]
        n_seg = len(a_all)

        if hint is not None and window is not None and window > 0:
            lo = max(0, int(hint) - int(window))
            hi = min(n_seg, int(hint) + int(window) + 1)
        else:
            lo, hi = 0, n_seg

        a = a_all[lo:hi]
        b = b_all[lo:hi]
        ab = b - a
        ab_len2 = np.einsum("ij,ij->i", ab, ab)
        # 重采样后相邻点不会重合；仍做保护避免除零
        ab_len2 = np.maximum(ab_len2, 1e-12)
        ap = point[None, :] - a
        u = np.clip(np.einsum("ij,ij->i", ap, ab) / ab_len2, 0.0, 1.0)
        closest = a + u[:, None] * ab
        diff = point[None, :] - closest
        dist2 = np.einsum("ij,ij->i", diff, diff)
        local_idx = int(np.argmin(dist2))
        idx = lo + local_idx

        t_par = float(u[local_idx])
        s0 = self.s[idx]
        s1 = self.s[idx + 1]
        s_val = float(s0 + t_par * (s1 - s0))

        seg = ab[local_idx]
        seg_len = float(math.hypot(seg[0], seg[1]))
        if seg_len < 1e-12:
            t_hat = self.tangents[idx]
        else:
            t_hat = seg / seg_len
        n_hat = np.array([-t_hat[1], t_hat[0]], dtype=np.float64)

        p_closest = closest[local_idx]
        lateral = float(np.dot(point - p_closest, n_hat))
        tangent_angle = float(math.atan2(t_hat[1], t_hat[0]))

        # 首末端“走廊端帽”：起点之后（沿 -切向）或终点之后（沿 +切向）的超出量
        overshoot = 0.0
        if idx == 0 and t_par <= 0.0:
            overshoot = max(0.0, float(-np.dot(point - self.centerline[0], self.tangents[0])))
        elif idx == n_seg - 1 and t_par >= 1.0:
            overshoot = max(0.0, float(np.dot(point - self.centerline[-1], self.tangents[-1])))

        remaining = max(0.0, self.length - s_val)
        return TrackProjection(
            index=idx,
            s=s_val,
            lateral=lateral,
            remaining=remaining,
            tangent_angle=tangent_angle,
            overshoot=overshoot,
        )

    def segment_slice(self, center_index: int, window: int) -> tuple[int, int]:
        """返回中心线局部搜索的线段下标范围 ``[lo, hi)``。"""
        n_seg = self.n_points - 1
        lo = max(0, int(center_index) - int(window))
        hi = min(n_seg, int(center_index) + int(window) + 1)
        return lo, hi

    def local_boundary_segments(
        self, center_index: int, window: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """取投影下标附近左右边界的局部线段集合，供射线求交加速。"""
        lo, hi = self.segment_slice(center_index, window)
        n_seg = self.n_points - 1
        a = np.concatenate(
            [self.boundary_a[lo:hi], self.boundary_a[n_seg + lo : n_seg + hi]], axis=0
        )
        b = np.concatenate(
            [self.boundary_b[lo:hi], self.boundary_b[n_seg + lo : n_seg + hi]], axis=0
        )
        return a, b

    def curvature(self) -> np.ndarray:
        """返回各中心线顶点处曲率估计 ``|dθ/ds|``（首尾为 0）。"""
        theta = np.unwrap(_tangent_angles(self.tangents))
        kappa = np.zeros(self.n_points, dtype=np.float64)
        if self.n_points >= 2:
            ds = np.maximum(np.diff(self.s), 1e-12)
            seg_k = np.abs(np.diff(theta)) / ds  # 每条线段中点处的曲率
            kappa[:-1] = np.maximum(kappa[:-1], seg_k)
            kappa[1:] = np.maximum(kappa[1:], seg_k)
        return kappa

    def min_turn_radius(self) -> float:
        """最小转弯半径（曲率最大值的倒数）；直道返回 ``inf``。"""
        kappa = self.curvature()
        max_k = float(np.max(kappa)) if len(kappa) else 0.0
        if max_k < 1e-9:
            return math.inf
        return 1.0 / max_k


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _tangent_angles(tangents: np.ndarray) -> np.ndarray:
    return np.arctan2(tangents[:, 1], tangents[:, 0])


def _polyline_tangents(points: np.ndarray, s: np.ndarray) -> np.ndarray:
    """中心差分计算单位切向量，首尾用单侧差分。"""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 2:
        raise ValueError("折线至少需要 2 个点")
    d = np.empty_like(pts)
    d[1:-1] = pts[2:] - pts[:-2]
    d[0] = pts[1] - pts[0]
    d[-1] = pts[-1] - pts[-2]
    norms = np.hypot(d[:, 0], d[:, 1])
    norms = np.maximum(norms, 1e-12)
    return d / norms[:, None]


# ---------------------------------------------------------------------------
# 赛道预设与注册表
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackSpec:
    """赛道预设定义。"""

    track_id: str
    difficulty: str
    control_points: tuple[tuple[float, float], ...]
    width: float = 6.0
    description: str = ""


# 控制点经过实测：straight 为直道；easy/medium/hard 的难度按最小转弯半径递减；
# 所有预设的最小转弯半径均大于车辆最小转弯半径（2.0）并留有裕量。
TRACK_SPECS: dict[str, TrackSpec] = {
    "straight": TrackSpec(
        track_id="straight",
        difficulty="straight",
        control_points=((0.0, 0.0), (40.0, 0.0), (80.0, 0.0)),
        description="直道（测试夹具，起终点相距 80）",
    ),
    "easy": TrackSpec(
        track_id="easy",
        difficulty="easy",
        control_points=(
            (0.0, 0.0),
            (16.0, 0.0),
            (30.0, 0.0),
            (42.0, 1.0),
            (52.0, 5.0),
            (60.0, 12.0),
            (66.0, 21.0),
            (70.0, 32.0),
            (76.0, 42.0),
            (86.0, 48.0),
            (98.0, 48.0),
        ),
        description="缓弯：直道接一个左转大弯再回直",
    ),
    "medium": TrackSpec(
        track_id="medium",
        difficulty="medium",
        control_points=(
            (0.0, 0.0),
            (12.0, 0.0),
            (22.0, 0.0),
            (32.0, 4.0),
            (40.0, 12.0),
            (48.0, 14.0),
            (56.0, 9.0),
            (62.0, 0.0),
            (70.0, -6.0),
            (80.0, -8.0),
            (90.0, -5.0),
            (98.0, 2.0),
            (106.0, 9.0),
            (116.0, 10.0),
            (128.0, 8.0),
        ),
        description="S 弯：连续反向弯道",
    ),
    "hard": TrackSpec(
        track_id="hard",
        difficulty="hard",
        control_points=(
            (0.0, 0.0),
            (12.0, 0.0),
            (22.0, 0.0),
            (29.0, 5.0),
            (32.0, 14.0),
            (28.0, 23.0),
            (20.0, 28.0),
            (16.0, 36.0),
            (20.0, 45.0),
            (30.0, 48.0),
            (40.0, 44.0),
            (44.0, 34.0),
            (50.0, 26.0),
            (60.0, 24.0),
            (68.0, 30.0),
            (70.0, 40.0),
            (78.0, 47.0),
            (90.0, 46.0),
        ),
        description="急弯：连续紧凑组合弯道",
    ),
}


def available_tracks() -> list[str]:
    """返回所有可用赛道 ID。"""
    return list(TRACK_SPECS)


def make_track(track_id: str = "straight", *, width: float | None = None) -> Track:
    """按预设 ID 构造赛道；``width`` 可覆盖预设宽度。"""
    if track_id not in TRACK_SPECS:
        raise KeyError(f"未知赛道 {track_id!r}，可选：{', '.join(TRACK_SPECS)}")
    spec = TRACK_SPECS[track_id]
    return Track.from_control_points(
        spec.control_points,
        spec.width if width is None else width,
        name=spec.track_id,
        difficulty=spec.difficulty,
    )
