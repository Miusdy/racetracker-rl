"""Adapter for Gymnasium CarRacing (P2, optional)."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

TARGET_IMAGE_SIZE = 84


def detect_carracing_id() -> str | None:
    """Return the available CarRacing environment id (v3 preferred, then v2)."""
    available = set(getattr(gym.envs.registry, "keys", lambda: [])())
    for env_id in ("CarRacing-v3", "CarRacing-v2"):
        if env_id in available:
            return env_id
    return None


def resize_frame(frame: np.ndarray, size: int = TARGET_IMAGE_SIZE) -> np.ndarray:
    """Resize an HxWx3 uint8 frame to size x size x 3."""
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected HxWx3 frame, got shape {frame.shape}")
    if frame.shape[0] == size and frame.shape[1] == size:
        return frame.astype(np.uint8, copy=False)
    try:
        from PIL import Image

        img = Image.fromarray(frame.astype(np.uint8)).resize(
            (size, size), Image.BILINEAR
        )
        return np.asarray(img, dtype=np.uint8)
    except ImportError:  # nearest-neighbor fallback
        idx_y = np.linspace(0, frame.shape[0] - 1, size).astype(int)
        idx_x = np.linspace(0, frame.shape[1] - 1, size).astype(int)
        return frame[idx_y][:, idx_x].astype(np.uint8)


class CarRacingAdapter(gym.Wrapper):
    """Resize CarRacing observations and optionally expose discrete actions."""

    def __init__(
        self,
        env: gym.Env,
        image_size: int = TARGET_IMAGE_SIZE,
        discrete: bool = False,
    ) -> None:
        super().__init__(env)
        self.image_size = int(image_size)
        self.discrete = discrete
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.image_size, self.image_size, 3),
            dtype=np.uint8,
        )
        if discrete:
            self.action_space = spaces.Discrete(5)

    @staticmethod
    def _discrete_to_continuous(action: int) -> np.ndarray:
        table = {
            0: np.array([-1.0, 0.0, 0.0], dtype=np.float32),
            1: np.array([0.0, 0.4, 0.0], dtype=np.float32),
            2: np.array([1.0, 0.0, 0.0], dtype=np.float32),
            3: np.array([0.0, 1.0, 0.0], dtype=np.float32),
            4: np.array([0.0, 0.0, 0.8], dtype=np.float32),
        }
        return table[int(action)]

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        return resize_frame(obs, self.image_size), info

    def step(
        self, action: Any
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.discrete:
            action = self._discrete_to_continuous(int(action))
        obs, reward, terminated, truncated, info = self.env.step(action)
        return resize_frame(obs, self.image_size), float(reward), terminated, truncated, info


def make_carracing(
    render_mode: str | None = None,
    image_size: int = TARGET_IMAGE_SIZE,
    discrete: bool = False,
) -> CarRacingAdapter:
    """Create a CarRacing adapter, auto-detecting the installed environment id."""
    env_id = detect_carracing_id()
    if env_id is None:
        raise RuntimeError("CarRacing environment is not registered in gymnasium")
    base = gym.make(env_id, render_mode=render_mode)
    return CarRacingAdapter(base, image_size=image_size, discrete=discrete)
