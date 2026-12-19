"""Ray sensors measuring distance from the car to the track boundaries."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .track import Track

DEFAULT_RAY_ANGLES_DEG = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)


@dataclass
class RaySensor:
    """Vectorized 2D ray-vs-boundary-segment intersection."""

    track: Track
    ray_angles_deg: tuple[float, ...] = DEFAULT_RAY_ANGLES_DEG
    max_range: float = 15.0

    def __post_init__(self) -> None:
        self.ray_angles = np.deg2rad(np.asarray(self.ray_angles_deg, dtype=np.float64))
        left = self.track.left_boundary
        right = self.track.right_boundary
        left_segments = np.stack([left[:-1], left[1:]], axis=1)
        right_segments = np.stack([right[:-1], right[1:]], axis=1)
        self._segments = np.concatenate([left_segments, right_segments], axis=0)
        self._a = self._segments[:, 0, :]
        self._e = self._segments[:, 1, :] - self._a

    @property
    def n_rays(self) -> int:
        return len(self.ray_angles)

    def cast(self, position: np.ndarray, heading: float) -> np.ndarray:
        """Return raw ray distances (clipped to ``max_range``)."""
        p = np.asarray(position, dtype=np.float64)
        angles = heading + self.ray_angles
        dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        # cross(u, v) = ux*vy - uy*vx
        denom = (
            dirs[:, None, 0] * self._e[None, :, 1]
            - dirs[:, None, 1] * self._e[None, :, 0]
        )
        w = self._a - p[None, :]
        num_t = w[:, 0] * self._e[:, 1] - w[:, 1] * self._e[:, 0]
        num_u = (
            w[None, :, 0] * dirs[:, None, 1]
            - w[None, :, 1] * dirs[:, None, 0]
        )
        parallel = np.abs(denom) < 1e-9
        safe_denom = np.where(parallel, 1.0, denom)
        t = num_t[None, :] / safe_denom
        u = num_u / safe_denom
        valid = (
            (~parallel)
            & (t > 1e-6)
            & (t <= self.max_range)
            & (u >= -1e-6)
            & (u <= 1.0 + 1e-6)
        )
        t_masked = np.where(valid, t, self.max_range)
        return np.min(t_masked, axis=1)

    def normalized(self, position: np.ndarray, heading: float) -> np.ndarray:
        return (self.cast(position, heading) / self.max_range).astype(np.float32)
