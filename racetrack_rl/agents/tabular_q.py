"""Tabular Q-learning agent with observation discretization."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


def estimate_state_space_size(
    n_rays: int,
    ray_bins: int,
    speed_bins: int = 4,
    heading_bins: int = 5,
    distance_bins: int = 5,
) -> int:
    """Return the number of discrete states for a ray-based tabular agent."""
    if min(n_rays, ray_bins, speed_bins, heading_bins, distance_bins) <= 0:
        raise ValueError("all bin counts must be positive")
    return int(ray_bins**n_rays * speed_bins * heading_bins * distance_bins)


@dataclass
class StateDiscretizer:
    """Discretize the low-dimensional observation into a compact state index.

    Default configuration (E1): 3 rays x 4 bins + speed 4 + heading 5 +
    distance 5 = 6400 states.
    """

    n_rays_total: int = 7
    ray_indices: tuple[int, ...] = (2, 3, 4)
    ray_bins: int = 4
    speed_bins: int = 4
    heading_bins: int = 5
    distance_bins: int = 5

    def __post_init__(self) -> None:
        self.ray_indices = tuple(int(i) for i in self.ray_indices)
        if not self.ray_indices:
            raise ValueError("ray_indices must not be empty")
        for idx in self.ray_indices:
            if idx < 0 or idx >= self.n_rays_total:
                raise ValueError(f"ray index {idx} out of range for {self.n_rays_total} rays")
        if min(self.ray_bins, self.speed_bins, self.heading_bins, self.distance_bins) <= 0:
            raise ValueError("all bin counts must be positive")

    @property
    def n_states(self) -> int:
        return int(
            self.ray_bins ** len(self.ray_indices)
            * self.speed_bins
            * self.heading_bins
            * self.distance_bins
        )

    @property
    def state_space_size(self) -> int:
        return self.n_states

    @staticmethod
    def _bin(value: float, low: float, high: float, bins: int) -> int:
        if high <= low:
            raise ValueError("bin range must be increasing")
        norm = (float(value) - low) / (high - low)
        idx = int(np.floor(norm * bins))
        return int(np.clip(idx, 0, bins - 1))

    def encode(self, obs: np.ndarray) -> int:
        arr = np.asarray(obs, dtype=np.float64).reshape(-1)
        expected = self.n_rays_total + 5
        if arr.size != expected:
            raise ValueError(f"expected observation of size {expected}, got {arr.size}")
        state = 0
        for idx in self.ray_indices:
            b = self._bin(arr[idx], 0.0, 1.0, self.ray_bins)
            state = state * self.ray_bins + b
        n = self.n_rays_total
        b_speed = self._bin(arr[n], 0.0, 1.0, self.speed_bins)
        state = state * self.speed_bins + b_speed
        b_heading = self._bin(arr[n + 1], -1.0, 1.0, self.heading_bins)
        state = state * self.heading_bins + b_heading
        b_dist = self._bin(arr[n + 3], 0.0, 1.0, self.distance_bins)
        state = state * self.distance_bins + b_dist
        return int(state)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ray_indices"] = list(self.ray_indices)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StateDiscretizer":
        data = dict(data)
        if "ray_indices" in data:
            data["ray_indices"] = tuple(data["ray_indices"])
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class TabularQConfig:
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20000
    seed: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TabularQConfig":
        data = dict(data or {})
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


def unpack_transition(transition: Any) -> tuple[np.ndarray, int, float, np.ndarray, bool, bool]:
    """Normalize tuple/dict/object transitions to a 6-tuple."""
    if isinstance(transition, dict):
        obs = transition["obs"]
        action = int(transition["action"])
        reward = float(transition["reward"])
        next_obs = transition.get("next_obs", transition.get("next_state"))
        terminated = bool(transition.get("terminated", False))
        truncated = bool(transition.get("truncated", False))
        return obs, action, reward, next_obs, terminated, truncated
    if isinstance(transition, (tuple, list)):
        if len(transition) == 5:
            obs, action, reward, next_obs, terminated = transition
            return obs, int(action), float(reward), next_obs, bool(terminated), False
        if len(transition) >= 6:
            obs, action, reward, next_obs, terminated, truncated = transition[:6]
            return obs, int(action), float(reward), next_obs, bool(terminated), bool(truncated)
        raise ValueError(f"unsupported transition length {len(transition)}")
    obs = transition.obs
    action = int(transition.action)
    reward = float(transition.reward)
    next_obs = getattr(transition, "next_obs", getattr(transition, "next_state", None))
    terminated = bool(getattr(transition, "terminated", False))
    truncated = bool(getattr(transition, "truncated", False))
    return obs, action, reward, next_obs, terminated, truncated


class TabularQAgent:
    """Online tabular Q-learning agent following the project Agent protocol."""

    def __init__(
        self,
        n_states: int | None = None,
        n_actions: int = 5,
        config: TabularQConfig | None = None,
        discretizer: StateDiscretizer | None = None,
        seed: int | None = None,
    ) -> None:
        self.config = config or TabularQConfig()
        self.discretizer = discretizer
        if n_states is None:
            if discretizer is None:
                raise ValueError("provide n_states or a discretizer")
            n_states = discretizer.n_states
        self.n_states = int(n_states)
        if self.discretizer is not None and self.discretizer.n_states != self.n_states:
            raise ValueError("discretizer n_states does not match n_states")
        self.n_actions = int(n_actions)
        self.q_table = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.rng = np.random.default_rng(self.config.seed if seed is None else int(seed))
        self.epsilon = float(self.config.epsilon_start)
        self.last_td_error = 0.0
        self.updates = 0

    def _state(self, obs: np.ndarray) -> int:
        if self.discretizer is not None:
            return self.discretizer.encode(obs)
        return int(obs)

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self.q_table[self._state(obs)].copy()

    def decay_epsilon(self, step: int) -> float:
        cfg = self.config
        if cfg.epsilon_decay_steps <= 0:
            self.epsilon = cfg.epsilon_end
        else:
            frac = min(max(step, 0) / cfg.epsilon_decay_steps, 1.0)
            self.epsilon = cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)
        return self.epsilon

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        state = self._state(obs)
        return int(np.argmax(self.q_table[state]))

    def observe(self, transition: Any) -> float:
        obs, action, reward, next_obs, terminated, truncated = unpack_transition(transition)
        del truncated  # time-limit truncation still bootstraps from next state
        state = self._state(obs)
        next_state = self._state(next_obs)
        target = reward
        if not terminated:
            target += self.config.gamma * float(np.max(self.q_table[next_state]))
        td_error = target - self.q_table[state, action]
        self.q_table[state, action] += self.config.alpha * td_error
        self.last_td_error = float(td_error)
        self.updates += 1
        return float(td_error)

    def update(self) -> None:
        """Online Q-learning already updates in ``observe``."""
        return None

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "epsilon": self.epsilon,
            "updates": self.updates,
            "config": asdict(self.config),
            "discretizer": self.discretizer.to_dict() if self.discretizer else None,
        }
        with p.open("wb") as fh:
            np.savez(fh, q_table=self.q_table, meta=np.array(json.dumps(meta)))

    def load(self, path: str | Path) -> "TabularQAgent":
        p = Path(path)
        if not p.exists() and p.with_suffix(p.suffix + ".npz").exists():
            p = p.with_suffix(p.suffix + ".npz")
        with p.open("rb") as fh:
            data = np.load(fh, allow_pickle=False)
            q_table = np.asarray(data["q_table"], dtype=np.float64)
            meta = json.loads(str(data["meta"].item()))
        if q_table.shape != (self.n_states, self.n_actions):
            raise ValueError(
                f"checkpoint shape {q_table.shape} does not match "
                f"{(self.n_states, self.n_actions)}"
            )
        self.q_table = q_table
        self.epsilon = float(meta.get("epsilon", self.epsilon))
        self.updates = int(meta.get("updates", 0))
        return self
