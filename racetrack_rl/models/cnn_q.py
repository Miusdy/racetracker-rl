"""CNN Q-network for CarRacing pixel observations (P2)."""
from __future__ import annotations

import torch
import torch.nn as nn


class CNNQNetwork(nn.Module):
    """Small convolutional Q-network for 84x84x3 RGB frames."""

    def __init__(self, n_actions: int, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, int(n_actions)),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # Accept HWC uint8/float frames and convert to NCHW float in [0, 1].
        if obs.ndim == 3:
            obs = obs.unsqueeze(0)
        if obs.shape[-1] in (1, 3) and obs.shape[1] not in (1, 3):
            obs = obs.permute(0, 3, 1, 2)
        obs = obs.float() / 255.0 if obs.dtype == torch.uint8 else obs.float()
        return self.head(self.features(obs))
