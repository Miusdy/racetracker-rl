"""MLP Q-network for DQN."""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class MLPQNetwork(nn.Module):
    """Fully connected Q-network mapping observations to action values."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_sizes: Sequence[int] = (128, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        last = int(obs_dim)
        for h in hidden_sizes:
            layers.append(nn.Linear(last, int(h)))
            layers.append(nn.ReLU())
            last = int(h)
        layers.append(nn.Linear(last, int(n_actions)))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
