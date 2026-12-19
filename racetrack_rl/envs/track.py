"""Track geometry: Catmull-Rom centerline, boundaries and nearest projection."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass
class Projection:
    """Result of projecting a point onto the track centerline."""

    s: float
    lateral: float
    tangent_heading: float
    distance: float
    point: np.ndarray


@dataclass
class Track:
    """Open 2D race track defined by a resampled centerline."""

    centerline: np.ndarray
    width: float
    name: str = "custom"
    closed: bool = False
    tangents: np.ndarray = field(init=False)
    normals: np.ndarray = field(init=False)
    cum_s: np.ndarray = field(init=False)
    segment_lengths: np.ndarray = field(init=False)
    length: float = field(init=False)
    left_boundary: np.ndarray = field(init=False)
    right_boundary: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.centerline = np.asarray(self.centerline, dtype=np.float64)
        if self.centerline.ndim != 2 or self.centerline.shape[1] != 2 or len(self.centerline) < 2:
            raise ValueError("centerline must be an array with shape (N>=2, 2)")
        if self.width <= 0:
            raise ValueError("track width must be positive")
        seg = np.diff(self.centerline, axis=0)
        seg_len = np.linalg.norm(seg, axis=1)
        if np.any(seg_len <= 1e-9):
            raise ValueError("centerline contains duplicate consecutive points")
        self.segment_lengths = seg_len
        self.cum_s = np.concatenate([[0.0], np.cumsum(seg_len)])
        self.length = float(self.cum_s[-1])
        seg_dir = seg / seg_len[:, None]
        tangents = np.empty_like(self.centerline)
        tangents[0] = seg_dir[0]
        tangents[-1] = seg_dir[-1]
        tangents[1:-1] = seg_dir[:-1] + seg_dir[1:]
        norms = np.linalg.norm(tangents, axis=1, keepdims=True)
        self.tangents = tangents / np.maximum(norms, 1e-12)
        # Left-hand normal in a standard y-up frame.
        self.normals = np.stack([-self.tangents[:, 1], self.tangents[:, 0]], axis=1)
        half = 0.5 * self.width
        self.left_boundary = self.centerline + self.normals * half
        self.right_boundary = self.centerline - self.normals * half

    @property
    def half_width(self) -> float:
        return 0.5 * self.width

    def start_pose(self) -> tuple[np.ndarray, float]:
        """Return the starting position (centerline[0]) and heading."""
        pos = self.centerline[0].copy()
        heading = float(np.arctan2(self.tangents[0, 1], self.tangents[0, 0]))
        return pos, heading

    def point_at(self, s: float) -> tuple[np.ndarray, float]:
        """Return centerline point and heading at arclength ``s``."""
        s = float(np.clip(s, 0.0, self.length))
        idx = int(np.searchsorted(self.cum_s, s, side="right") - 1)
        idx = int(np.clip(idx, 0, len(self.centerline) - 2))
        seg_len = self.segment_lengths[idx]
        t = (s - self.cum_s[idx]) / seg_len if seg_len > 0 else 0.0
        point = self.centerline[idx] + t * (self.centerline[idx + 1] - self.centerline[idx])
        tangent = self.tangents[idx] * (1.0 - t) + self.tangents[idx + 1] * t
        heading = float(np.arctan2(tangent[1], tangent[0]))
        return point, heading

    def nearest(self, point: np.ndarray) -> Projection:
        """Project ``point`` onto the centerline using vectorized segment search."""
        p = np.asarray(point, dtype=np.float64)
        a = self.centerline[:-1]
        b = self.centerline[1:]
        ab = b - a
        len2 = np.einsum("ij,ij->i", ab, ab)
        ap = p[None, :] - a
        t = np.clip(np.einsum("ij,ij->i", ap, ab) / len2, 0.0, 1.0)
        proj = a + t[:, None] * ab
        diff = p[None, :] - proj
        dist2 = np.einsum("ij,ij->i", diff, diff)
        idx = int(np.argmin(dist2))
        seg = ab[idx]
        seg_len = self.segment_lengths[idx]
        seg_dir = seg / seg_len
        normal = np.array([-seg_dir[1], seg_dir[0]], dtype=np.float64)
        lateral = float(np.dot(p - proj[idx], normal))
        s = float(self.cum_s[idx] + t[idx] * seg_len)
        tangent = self.tangents[idx] * (1.0 - t[idx]) + self.tangents[idx + 1] * t[idx]
        tangent = tangent / max(float(np.linalg.norm(tangent)), 1e-12)
        heading = float(np.arctan2(tangent[1], tangent[0]))
        return Projection(
            s=s,
            lateral=lateral,
            tangent_heading=heading,
            distance=float(np.sqrt(dist2[idx])),
            point=proj[idx].copy(),
        )


def _catmull_rom(points: np.ndarray, samples_per_segment: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("at least two control points are required")
    padded = np.vstack([pts[0], pts, pts[-1]])
    out: list[np.ndarray] = []
    ts = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        for t in ts:
            t2, t3 = t * t, t * t * t
            q = 0.5 * (
                2.0 * p1
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(q)
    out.append(pts[-1])
    return np.asarray(out, dtype=np.float64)


def _resample_polyline(points: np.ndarray, n_points: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    targets = np.linspace(0.0, total, n_points)
    x = np.interp(targets, cum, points[:, 0])
    y = np.interp(targets, cum, points[:, 1])
    return np.stack([x, y], axis=1)


def build_track(
    control_points: Iterable[Iterable[float]],
    width: float = 4.0,
    n_points: int = 80,
    name: str = "custom",
) -> Track:
    """Create a smooth track from control points via Catmull-Rom + arc-length resampling."""
    dense = _catmull_rom(np.asarray(list(control_points), dtype=np.float64), 24)
    centerline = _resample_polyline(dense, n_points)
    return Track(centerline=centerline, width=width, name=name)


TRACK_CONTROL_POINTS: dict[str, list[tuple[float, float]]] = {
    "straight": [(0.0, 0.0), (8.0, 0.0), (16.0, 0.0), (24.0, 0.0)],
    "easy": [(0.0, 0.0), (9.0, 0.0), (18.0, 1.5), (27.0, 5.0)],
    "medium": [(0.0, 0.0), (9.0, 0.0), (18.0, 4.0), (27.0, -4.0), (36.0, 0.0)],
    "hard": [
        (0.0, 0.0),
        (9.0, 0.0),
        (18.0, 3.5),
        (27.0, -3.5),
        (36.0, 3.5),
        (45.0, -2.5),
        (54.0, 0.0),
    ],
}

DEFAULT_TRACK_WIDTH = 4.4


def get_track(track_id: str, width: float = DEFAULT_TRACK_WIDTH, n_points: int = 80) -> Track:
    """Return a built-in track by identifier (straight/easy/medium/hard)."""
    if track_id not in TRACK_CONTROL_POINTS:
        raise KeyError(f"unknown track_id {track_id!r}; available: {sorted(TRACK_CONTROL_POINTS)}")
    return build_track(TRACK_CONTROL_POINTS[track_id], width=width, n_points=n_points, name=track_id)


def list_tracks() -> list[str]:
    return list(TRACK_CONTROL_POINTS)
