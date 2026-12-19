"""Gymnasium race environment for the 2D track racing task."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .car import Car, CarConfig
from .rewards import RewardConfig, RewardFunction
from .sensors import DEFAULT_RAY_ANGLES_DEG, RaySensor
from .track import Track, get_track

DISCRETE_ACTIONS: tuple[tuple[float, float], ...] = (
    (-1.0, 0.4),  # 0 left
    (0.0, 0.4),   # 1 straight
    (1.0, 0.4),   # 2 right
    (0.0, 1.0),   # 3 accelerate
    (0.0, -0.6),  # 4 brake
)


class RaceEnv(gym.Env):
    """Open-track racing environment with low-dimensional ray observations."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        track: Track | str | None = None,
        reward_fn: RewardFunction | None = None,
        action_mode: str = "discrete5",
        render_mode: str | None = None,
        max_steps: int = 1000,
        car_config: CarConfig | None = None,
        ray_angles_deg: tuple[float, ...] = DEFAULT_RAY_ANGLES_DEG,
        max_range: float = 15.0,
        finish_tolerance: float = 0.5,
    ) -> None:
        super().__init__()
        if isinstance(track, str):
            track = get_track(track)
        elif track is None:
            track = get_track("straight")
        self.track: Track = track
        self.reward_fn = reward_fn if reward_fn is not None else RewardFunction(RewardConfig())
        self.action_mode = action_mode
        self.render_mode = render_mode
        self.max_steps = int(max_steps)
        self.finish_tolerance = float(finish_tolerance)
        self.car_config = car_config or CarConfig()
        self.car = Car(self.car_config)
        self.sensor = RaySensor(track, ray_angles_deg=ray_angles_deg, max_range=max_range)
        self.max_range = float(max_range)
        self.step_count = 0
        self._prev_obs: np.ndarray | None = None

        obs_dim = self.sensor.n_rays + 5
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        if action_mode == "discrete5":
            self.action_space = spaces.Discrete(5)
        elif action_mode == "continuous":
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(2,), dtype=np.float32
            )
        else:
            raise ValueError(f"unknown action_mode {action_mode!r}")

        self._pygame = None
        self._screen = None

    @property
    def n_rays(self) -> int:
        return self.sensor.n_rays

    def _set_track(self, track: Track) -> None:
        self.track = track
        self.sensor = RaySensor(
            track,
            ray_angles_deg=self.sensor.ray_angles_deg,
            max_range=self.max_range,
        )
        self.reward_fn.reset(track)

    def _obs_and_metrics(self) -> tuple[np.ndarray, dict[str, Any]]:
        proj = self.track.nearest(self.car.position)
        rays = self.sensor.normalized(self.car.position, self.car.psi)
        speed_norm = float(np.clip(self.car.v / self.car_config.max_speed, 0.0, 1.0))
        heading_error = float(
            (self.car.psi - proj.tangent_heading + np.pi) % (2.0 * np.pi) - np.pi
        )
        remaining = max(self.track.length - proj.s, 0.0)
        distance_norm = float(np.clip(remaining / self.track.length, 0.0, 1.0))
        lateral_norm = float(
            np.clip(proj.lateral / self.track.half_width, -1.0, 1.0)
        )
        obs = np.concatenate(
            [
                rays,
                np.array(
                    [
                        speed_norm,
                        np.sin(heading_error),
                        np.cos(heading_error),
                        distance_norm,
                        lateral_norm,
                    ],
                    dtype=np.float32,
                ),
            ]
        ).astype(np.float32)
        metrics = {
            "projection": proj,
            "speed_norm": speed_norm,
            "heading_error": heading_error,
            "remaining_distance": remaining,
            "lateral_offset": float(proj.lateral),
            "distance_norm": distance_norm,
        }
        return obs, metrics

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        track_id = options.get("track_id")
        if track_id is not None:
            if isinstance(track_id, Track):
                self._set_track(track_id)
            elif isinstance(self.track, Track) and self.track.name == track_id and self.track is not None:
                pass
            else:
                self._set_track(get_track(str(track_id)))
        else:
            self.reward_fn.reset(self.track)

        pos, heading = self.track.start_pose()
        if options.get("randomize_start", False):
            half = self.track.half_width
            lateral = float(self.np_random.uniform(-0.25, 0.25) * half)
            pos = pos + self.track.normals[0] * lateral
            heading = heading + float(self.np_random.uniform(-0.08, 0.08))
        self.car.reset(pos, heading, speed=0.0)
        self.step_count = 0
        obs, metrics = self._obs_and_metrics()
        self._prev_obs = obs
        info: dict[str, Any] = {
            "track_id": self.track.name,
            "step": 0,
            "finished": False,
            "wall_hit": False,
            "success": False,
            "remaining_distance": metrics["remaining_distance"],
            "lateral_offset": metrics["lateral_offset"],
            "speed": self.car.speed,
            "speed_norm": metrics["speed_norm"],
            "heading_error": metrics["heading_error"],
            "reward_components": {
                "alive": 0.0,
                "forward": 0.0,
                "terminal": 0.0,
                "shaping": 0.0,
                "total": 0.0,
            },
        }
        return obs, info

    def _decode_action(self, action: Any) -> tuple[float, float]:
        if self.action_mode == "discrete5":
            idx = int(np.asarray(action).item())
            if idx < 0 or idx >= len(DISCRETE_ACTIONS):
                raise ValueError(f"invalid discrete action {idx}")
            return DISCRETE_ACTIONS[idx]
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if arr.size != 2:
            raise ValueError("continuous action must have two elements")
        return float(np.clip(arr[0], -1.0, 1.0)), float(np.clip(arr[1], -1.0, 1.0))

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        prev_obs = self._prev_obs if self._prev_obs is not None else self._obs_and_metrics()[0]
        steer, longitudinal = self._decode_action(action)
        self.car.step(steer, longitudinal)
        self.step_count += 1

        next_obs, metrics = self._obs_and_metrics()
        proj = metrics["projection"]
        margin = self.track.half_width - self.car_config.car_radius
        remaining = metrics["remaining_distance"]
        finished = bool(
            remaining <= self.finish_tolerance
            and abs(metrics["lateral_offset"]) <= self.track.half_width
        )
        wall_hit = bool(abs(metrics["lateral_offset"]) > margin and not finished)
        terminated = bool(finished or wall_hit)
        truncated = bool((not terminated) and self.step_count >= self.max_steps)

        info: dict[str, Any] = {
            "track_id": self.track.name,
            "step": self.step_count,
            "finished": finished,
            "wall_hit": wall_hit,
            "success": finished,
            "remaining_distance": remaining,
            "lateral_offset": metrics["lateral_offset"],
            "speed": self.car.speed,
            "speed_norm": metrics["speed_norm"],
            "heading_error": metrics["heading_error"],
            "s": float(proj.s),
        }
        reward, components = self.reward_fn.compute(
            prev_obs, action, next_obs, terminated, truncated, info
        )
        info["reward_components"] = components
        self._prev_obs = next_obs

        if self.render_mode == "human":
            self.render()
        return next_obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        try:
            import pygame  # lazy import: training path must not require a display
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("pygame is required for rendering") from exc
        width_px, height_px = 640, 480
        if self._pygame is None:
            self._pygame = pygame
            if self.render_mode == "human":
                pygame.init()
                self._screen = pygame.display.set_mode((width_px, height_px))
            else:
                self._screen = pygame.Surface((width_px, height_px))
        surface = self._screen
        surface.fill((30, 30, 30))
        pts = self.track.centerline
        min_xy = pts.min(axis=0) - self.track.half_width
        max_xy = pts.max(axis=0) + self.track.half_width
        span = np.maximum(max_xy - min_xy, 1e-6)
        scale = min((width_px - 40) / span[0], (height_px - 40) / span[1])

        def to_px(p: np.ndarray) -> tuple[int, int]:
            q = (p - min_xy) * scale + 20.0
            return int(q[0]), int(height_px - q[1])

        for boundary in (self.track.left_boundary, self.track.right_boundary):
            pygame.draw.lines(
                surface, (200, 200, 200), False, [to_px(p) for p in boundary], 2
            )
        pygame.draw.lines(
            surface, (90, 90, 90), False, [to_px(p) for p in self.track.centerline], 1
        )
        cx, cy = to_px(self.car.position)
        pygame.draw.circle(surface, (240, 80, 80), (cx, cy), max(3, int(0.4 * scale)))
        if self.render_mode == "human":
            pygame.display.flip()
            return None
        arr = pygame.surfarray.array3d(surface)
        return np.transpose(arr, (1, 0, 2))

    def close(self) -> None:
        if self._pygame is not None and self.render_mode == "human":
            self._pygame.quit()
        self._pygame = None
        self._screen = None
