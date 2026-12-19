"""Actor-critic networks for continuous-action PPO."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def _mlp(in_dim: int, hidden_sizes: Sequence[int], activation: type[nn.Module] = nn.Tanh) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for h in hidden_sizes:
        layers.append(nn.Linear(last, int(h)))
        layers.append(activation())
        last = int(h)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian actor and state-value critic sharing separate MLP trunks."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: Sequence[int] = (64, 64),
        log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.actor = _mlp(self.obs_dim, self.hidden_sizes)
        self.actor_mean = nn.Linear(self.hidden_sizes[-1], self.act_dim)
        self.critic = _mlp(self.obs_dim, self.hidden_sizes)
        self.critic_head = nn.Linear(self.hidden_sizes[-1], 1)
        self.log_std = nn.Parameter(torch.full((self.act_dim,), float(log_std_init)))
        # Small init keeps initial actions close to zero.
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
        nn.init.constant_(self.actor_mean.bias, 0.0)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.constant_(self.critic_head.bias, 0.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(self.actor(obs))
        log_std = torch.clamp(self.log_std, -5.0, 2.0)
        std = torch.exp(log_std).expand_as(mean)
        value = self.critic_head(self.critic(obs)).squeeze(-1)
        return mean, std, value

    def distribution(self, obs: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        mean, std, value = self.forward(obs)
        return Normal(mean, std), value

    def act_with_info(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> dict[str, np.ndarray | float]:
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32), dtype=torch.float32)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        with torch.no_grad():
            dist, value = self.distribution(obs_t)
            if deterministic:
                raw = dist.mean
                log_prob = torch.zeros(raw.shape[0], dtype=torch.float32)
            else:
                raw = dist.sample()
                log_prob = dist.log_prob(raw).sum(dim=-1)
        raw_np = raw.squeeze(0).cpu().numpy().astype(np.float32)
        env_action = np.clip(raw_np, -1.0, 1.0).astype(np.float32)
        return {
            "action": env_action,
            "raw_action": raw_np,
            "log_prob": float(log_prob.squeeze(0).item()),
            "value": float(value.squeeze(0).item()),
        }

    def evaluate_actions(
        self, obs: torch.Tensor, raw_actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, value = self.distribution(obs)
        log_prob = dist.log_prob(raw_actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value
