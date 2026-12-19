"""Deep Q-Network agent."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..models.mlp_q import MLPQNetwork
from ..utils.seed import set_seed
from .replay_buffer import ReplayBuffer


@dataclass
class DQNConfig:
    obs_dim: int = 0
    n_actions: int = 5
    hidden_sizes: tuple[int, ...] = (128, 128)
    lr: float = 3e-4
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 100000
    warmup_steps: int = 1000
    target_update_interval: int = 1000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20000
    double_dqn: bool = True
    grad_clip: float = 10.0
    seed: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "DQNConfig":
        data = dict(data or {})
        if "hidden_sizes" in data and data["hidden_sizes"] is not None:
            data["hidden_sizes"] = tuple(int(h) for h in data["hidden_sizes"])
        if "n_actions" in data:
            data.setdefault("n_actions", data["n_actions"])
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


class DQNAgent:
    """DQN with replay buffer, target network, epsilon-greedy and Huber loss."""

    def __init__(
        self,
        obs_dim: int | None = None,
        n_actions: int | None = None,
        config: DQNConfig | None = None,
        seed: int | None = None,
    ) -> None:
        if config is None:
            config = DQNConfig(
                obs_dim=int(obs_dim or 0),
                n_actions=int(n_actions or 5),
                seed=int(seed or 0),
            )
        else:
            if obs_dim is not None:
                config.obs_dim = int(obs_dim)
            if n_actions is not None:
                config.n_actions = int(n_actions)
            if seed is not None:
                config.seed = int(seed)
        if config.obs_dim <= 0:
            raise ValueError("obs_dim must be positive")
        self.config = config
        set_seed(config.seed)
        self.device = torch.device("cpu")
        self.q_net = MLPQNetwork(config.obs_dim, config.n_actions, config.hidden_sizes).to(self.device)
        self.target_net = MLPQNetwork(config.obs_dim, config.n_actions, config.hidden_sizes).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=config.lr)
        self.buffer = ReplayBuffer(config.buffer_capacity, config.obs_dim, seed=config.seed)
        self.rng = np.random.default_rng(config.seed)
        self.epsilon = float(config.epsilon_start)
        self.total_steps = 0
        self.learn_steps = 0
        self.target_syncs = 0
        self.last_q_mean = 0.0

    def decay_epsilon(self) -> float:
        cfg = self.config
        if cfg.epsilon_decay_steps <= 0:
            self.epsilon = cfg.epsilon_end
        else:
            frac = min(self.total_steps / cfg.epsilon_decay_steps, 1.0)
            self.epsilon = cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start)
        return self.epsilon

    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32), dtype=torch.float32)
        if obs_t.ndim == 1:
            obs_t = obs_t.unsqueeze(0)
        return self.q_net(obs_t).squeeze(0).cpu().numpy()

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.config.n_actions))
        return int(np.argmax(self.q_values(obs)))

    def observe(self, transition: Any) -> None:
        self.buffer.add(transition)
        self.total_steps += 1
        self.decay_epsilon()

    def _compute_targets(self, rewards: torch.Tensor, next_obs: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.config.double_dqn:
                next_actions = self.q_net(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_obs).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_net(next_obs).max(dim=1).values
            # terminated mask only: truncated timeouts keep bootstrapping.
            return rewards + self.config.gamma * next_q * (1.0 - terminated)

    def update(self) -> dict[str, float] | None:
        cfg = self.config
        if len(self.buffer) < max(cfg.batch_size, cfg.warmup_steps):
            return None
        batch = self.buffer.sample(cfg.batch_size)
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.int64, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        terminated = torch.as_tensor(batch["terminated"], dtype=torch.float32, device=self.device)

        q_values = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        targets = self._compute_targets(rewards, next_obs, terminated)
        loss = nn.functional.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), cfg.grad_clip)
        self.optimizer.step()
        self.learn_steps += 1
        self.last_q_mean = float(q_values.detach().mean().item())

        synced = False
        if cfg.target_update_interval > 0 and self.learn_steps % cfg.target_update_interval == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
            self.target_syncs += 1
            synced = True
        return {
            "loss": float(loss.item()),
            "q_mean": self.last_q_mean,
            "target_synced": 1.0 if synced else 0.0,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "q_net": self.q_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "config": asdict(self.config),
                "total_steps": self.total_steps,
                "learn_steps": self.learn_steps,
                "target_syncs": self.target_syncs,
                "epsilon": self.epsilon,
            },
            p,
        )

    def load(self, path: str | Path) -> "DQNAgent":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        self.q_net.load_state_dict(payload["q_net"])
        self.target_net.load_state_dict(payload.get("target_net", payload["q_net"]))
        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        self.total_steps = int(payload.get("total_steps", 0))
        self.learn_steps = int(payload.get("learn_steps", 0))
        self.target_syncs = int(payload.get("target_syncs", 0))
        self.epsilon = float(payload.get("epsilon", self.epsilon))
        return self
