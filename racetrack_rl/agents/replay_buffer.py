"""Preallocated replay buffer for off-policy DQN training."""
from __future__ import annotations

from typing import Any

import numpy as np


class ReplayBuffer:
    """Circular replay buffer storing transitions with termination flags."""

    def __init__(self, capacity: int, obs_dim: int, seed: int = 0) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=bool)
        self.truncated = np.zeros(self.capacity, dtype=bool)
        self.pointer = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        obs: Any,
        action: int | None = None,
        reward: float | None = None,
        next_obs: Any = None,
        terminated: bool | None = None,
        truncated: bool = False,
    ) -> None:
        if action is None and reward is None:
            obs, action, reward, next_obs, terminated, truncated = self._unpack(obs)
        idx = self.pointer
        self.obs[idx] = np.asarray(obs, dtype=np.float32)
        self.next_obs[idx] = np.asarray(next_obs, dtype=np.float32)
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.terminated[idx] = bool(terminated)
        self.truncated[idx] = bool(truncated)
        self.pointer = (self.pointer + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    @staticmethod
    def _unpack(transition: Any) -> tuple[Any, int, float, Any, bool, bool]:
        if isinstance(transition, dict):
            return (
                transition["obs"],
                int(transition["action"]),
                float(transition["reward"]),
                transition.get("next_obs", transition.get("next_state")),
                bool(transition.get("terminated", False)),
                bool(transition.get("truncated", False)),
            )
        if isinstance(transition, (tuple, list)):
            if len(transition) == 5:
                obs, action, reward, next_obs, terminated = transition
                return obs, int(action), float(reward), next_obs, bool(terminated), False
            if len(transition) >= 6:
                obs, action, reward, next_obs, terminated, truncated = transition[:6]
                return obs, int(action), float(reward), next_obs, bool(terminated), bool(truncated)
            raise ValueError("transition tuple must have 5 or 6 elements")
        return (
            transition.obs,
            int(transition.action),
            float(transition.reward),
            getattr(transition, "next_obs", getattr(transition, "next_state", None)),
            bool(getattr(transition, "terminated", False)),
            bool(getattr(transition, "truncated", False)),
        )

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size < batch_size:
            raise ValueError(
                f"not enough transitions to sample {batch_size} (have {self.size})"
            )
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "terminated": self.terminated[idx],
            "truncated": self.truncated[idx],
        }
