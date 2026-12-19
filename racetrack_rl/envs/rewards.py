"""Reward function with optional potential-based shaping."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .track import Track


@dataclass
class RewardConfig:
    """Parameters for the composite reward."""

    alive_reward: float = 0.1
    forward_coeff: float = 0.5
    finish_reward: float = 100.0
    wall_penalty: float = -10.0
    shaping_beta: float = 0.0
    gamma: float = 0.99

    def __post_init__(self) -> None:
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must be in [0, 1)")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RewardConfig":
        data = dict(data or {})
        # Allow nested {"shaping": {"beta": ...}} as well as flat keys.
        shaping = data.pop("shaping", None)
        if isinstance(shaping, dict):
            if "beta" in shaping:
                data.setdefault("shaping_beta", shaping["beta"])
            if "gamma" in shaping:
                data.setdefault("gamma", shaping["gamma"])
        if "beta" in data:
            data["shaping_beta"] = data.pop("beta")
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


class RewardFunction:
    """Composite reward: alive + forward + terminal + potential shaping.

    ``Phi(s) = -d(s) / L``.  ``Phi`` is set to zero only for true terminal
    states (finish or wall hit); time-limit truncation keeps the real
    ``Phi(s')`` and bootstraps in the learner.
    """

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()
        self.track: Track | None = None

    def reset(self, track: Track) -> None:
        self.track = track

    def _distance_norm(self, obs: np.ndarray) -> float:
        # Observation layout: n_rays ray distances, speed, sin, cos, d/L, lateral.
        return float(obs[-2])

    def compute(
        self,
        obs: np.ndarray,
        action: Any,
        next_obs: np.ndarray,
        terminated: bool,
        truncated: bool,
        info: dict[str, Any],
    ) -> tuple[float, dict[str, float]]:
        cfg = self.config
        wall_hit = bool(info.get("wall_hit", False))
        finished = bool(info.get("finished", False))

        alive = 0.0 if wall_hit else cfg.alive_reward
        n_rays = len(next_obs) - 5
        speed_norm = float(info.get("speed_norm", next_obs[n_rays]))
        cos_err = float(np.cos(info.get("heading_error", 0.0))) if "heading_error" in info else float(next_obs[n_rays + 2])
        forward = cfg.forward_coeff * speed_norm * cos_err

        if finished:
            terminal = cfg.finish_reward
        elif wall_hit:
            terminal = cfg.wall_penalty
        else:
            terminal = 0.0

        phi_prev = -self._distance_norm(obs)
        if terminated:
            phi_next = 0.0
        else:
            # Truncated timeouts retain the true potential value.
            phi_next = -self._distance_norm(next_obs)
        shaping = cfg.shaping_beta * (cfg.gamma * phi_next - phi_prev)
        total = float(alive + forward + terminal + shaping)
        components = {
            "alive": float(alive),
            "forward": float(forward),
            "terminal": float(terminal),
            "shaping": float(shaping),
            "total": total,
        }
        return total, components

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.config)
