"""A fully connected action-value network."""
import torch
from torch import nn


class MLPQ(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: tuple[int, ...] = (128, 128)):
        super().__init__()
        if min(obs_dim, action_dim, *hidden) <= 0:
            raise ValueError("Network dimensions must be positive")
        layers: list[nn.Module] = []
        size = obs_dim
        for width in hidden:
            layers.extend((nn.Linear(size, width), nn.ReLU()))
            size = width
        layers.append(nn.Linear(size, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
