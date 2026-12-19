"""Observation wrappers and simple normalization helpers."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


class RunningMeanStd:
    """Welford running mean/variance tracker."""

    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 0.0

    def update(self, batch: np.ndarray) -> None:
        batch = np.asarray(batch, dtype=np.float64)
        if batch.ndim == len(self.mean.shape):
            batch = batch[None, ...]
        batch_count = batch.shape[0]
        if batch_count == 0:
            return
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + delta**2 * self.count * batch_count / total
        )
        self.mean = new_mean
        self.var = m2 / total
        self.count = total


class NormalizeObservation(gym.ObservationWrapper):
    """Normalize observations with running statistics and clip to [-10, 10]."""

    def __init__(self, env: gym.Env, clip: float = 10.0) -> None:
        super().__init__(env)
        self.clip = clip
        shape = env.observation_space.shape or ()
        self.rms = RunningMeanStd(shape)
        self.obs_rms = self.rms

    def observation(self, observation: np.ndarray) -> np.ndarray:
        obs = np.asarray(observation, dtype=np.float64)
        self.rms.update(obs)
        norm = (obs - self.rms.mean) / np.sqrt(self.rms.var + 1e-8)
        return np.clip(norm, -self.clip, self.clip).astype(np.float32)

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info
