"""Kinematic bicycle car model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CarConfig:
    max_speed: float = 8.0
    max_steer: float = 0.5
    wheelbase: float = 2.0
    throttle_accel: float = 4.0
    brake_decel: float = 8.0
    drag: float = 0.25
    dt: float = 0.1
    car_radius: float = 0.25


class Car:
    """Kinematic bicycle model with state (x, y, psi, v)."""

    def __init__(self, config: CarConfig | None = None) -> None:
        self.config = config or CarConfig()
        self.x = 0.0
        self.y = 0.0
        self.psi = 0.0
        self.v = 0.0

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def speed(self) -> float:
        return float(self.v)

    def reset(self, position: np.ndarray, heading: float, speed: float = 0.0) -> None:
        self.x = float(position[0])
        self.y = float(position[1])
        self.psi = float(heading)
        self.v = float(np.clip(speed, 0.0, self.config.max_speed))

    def step(self, steer: float, longitudinal: float) -> None:
        """Advance one step with continuous controls in [-1, 1]."""
        cfg = self.config
        steer = float(np.clip(steer, -1.0, 1.0))
        longitudinal = float(np.clip(longitudinal, -1.0, 1.0))
        if longitudinal >= 0.0:
            self.v += cfg.throttle_accel * longitudinal * cfg.dt
        else:
            self.v += cfg.brake_decel * longitudinal * cfg.dt
        # Mild drag keeps the car from drifting at zero throttle.
        self.v -= cfg.drag * self.v * cfg.dt
        self.v = float(np.clip(self.v, 0.0, cfg.max_speed))
        # steer=-1 means left (counter-clockwise in a y-up frame).
        delta = -steer * cfg.max_steer
        angular_velocity = self.v / cfg.wheelbase * np.tan(delta)
        self.psi += angular_velocity * cfg.dt
        # Wrap heading to [-pi, pi] to avoid drift.
        self.psi = float((self.psi + np.pi) % (2.0 * np.pi) - np.pi)
        self.x += self.v * np.cos(self.psi) * cfg.dt
        self.y += self.v * np.sin(self.psi) * cfg.dt
