"""Discrete-action DQN with optional Double DQN targets."""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from racetrack_rl.agents.replay_buffer import ReplayBuffer, Transition
from racetrack_rl.models.mlp_q import MLPQ


@dataclass
class DQNConfig:
    gamma: float = 0.99
    learning_rate: float = 3e-4
    batch_size: int = 64
    capacity: int = 100_000
    target_interval: int = 1000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20_000
    warmup: int = 1000
    hidden: tuple[int, ...] = (128, 128)
    double_dqn: bool = True
    loss: str = "huber"

    def __post_init__(self) -> None:
        if not 0 <= self.gamma <= 1 or self.learning_rate <= 0:
            raise ValueError("Invalid discount or learning rate")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Invalid epsilon range")
        self.hidden = tuple(self.hidden)
        if not self.hidden or any(n <= 0 for n in self.hidden):
            raise ValueError("Hidden sizes must be positive")
        if self.loss not in ("huber", "mse"):
            raise ValueError("Unsupported loss")
        if self.epsilon_decay_steps < 0 or min(self.batch_size, self.capacity, self.target_interval) <= 0:
            raise ValueError("Sizes and intervals must be positive")
        if self.capacity < self.batch_size or self.warmup < 0:
            raise ValueError("Invalid replay capacity or warmup")

    @classmethod
    def from_schema(cls, agent: dict) -> "DQNConfig":
        """Translate the shared, validated agent configuration."""
        if agent["name"] != "dqn":
            raise ValueError("Expected agent.name=dqn")
        return cls(gamma=agent["gamma"], learning_rate=agent["lr"],
                   batch_size=agent["batch_size"], capacity=agent["buffer_capacity"],
                   target_interval=agent["target_update_steps"], epsilon_start=agent["eps_start"],
                   epsilon_end=agent["eps_end"], epsilon_decay_steps=agent["eps_decay_steps"],
                   warmup=agent["warmup_steps"], hidden=tuple(agent["hidden_sizes"]), loss=agent["loss"])


def td_targets(rewards: torch.Tensor, terminated: torch.Tensor,
               next_values: torch.Tensor, gamma: float) -> torch.Tensor:
    """Only true termination suppresses bootstrapping."""
    return rewards + gamma * (1 - terminated.float()) * next_values


class DQNAgent:
    def __init__(self, obs_dim: int, action_dim: int, config: DQNConfig | None = None,
                 seed: int = 0, device: str = "cpu"):
        self.config = config or DQNConfig()
        self.obs_dim, self.action_dim = int(obs_dim), int(action_dim)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        self.buffer = ReplayBuffer(self.config.capacity, obs_dim, seed)
        self.online = MLPQ(obs_dim, action_dim, tuple(self.config.hidden)).to(self.device)
        self.target = MLPQ(obs_dim, action_dim, tuple(self.config.hidden)).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.config.learning_rate)
        self.steps = 0
        self.target_syncs = 0

    @property
    def epsilon(self) -> float:
        if self.config.epsilon_decay_steps == 0:
            return self.config.epsilon_end
        fraction = min(1.0, self.steps / self.config.epsilon_decay_steps)
        return self.config.epsilon_start + fraction * (self.config.epsilon_end - self.config.epsilon_start)

    def act(self, obs: np.ndarray, explore: bool = True) -> int:
        x = np.asarray(obs, dtype=np.float32)
        if x.shape != (self.obs_dim,):
            raise ValueError("Unexpected observation shape")
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_dim))
        with torch.no_grad():
            return int(self.online(torch.as_tensor(x, device=self.device)).argmax().item())

    def observe(self, transition: Transition) -> None:
        if not 0 <= transition.action < self.action_dim:
            raise ValueError("Invalid action")
        self.buffer.add(transition)
        self.steps += 1

    def update(self) -> dict[str, float] | None:
        if self.steps < self.config.warmup or len(self.buffer) < self.config.batch_size:
            return None
        batch = {k: torch.as_tensor(v, device=self.device)
                 for k, v in self.buffer.sample(self.config.batch_size).items()}
        q = self.online(batch["obs"]).gather(1, batch["actions"].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(batch["next_obs"])
            if self.config.double_dqn:
                actions = self.online(batch["next_obs"]).argmax(dim=1, keepdim=True)
                values = next_q.gather(1, actions).squeeze(1)
            else:
                values = next_q.max(dim=1).values
            targets = td_targets(batch["rewards"], batch["terminated"], values, self.config.gamma)
        loss = F.smooth_l1_loss(q, targets) if self.config.loss == "huber" else F.mse_loss(q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        if self.steps % self.config.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
            self.target_syncs += 1
        return {"loss": float(loss.item()), "q_mean": float(q.detach().mean().item()),
                "target_syncs": float(self.target_syncs)}

    def save(self, path: str | Path) -> None:
        """Save model, optimizer and replay state for continuation."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.config), "obs_dim": self.obs_dim,
                    "action_dim": self.action_dim, "online": self.online.state_dict(),
                    "target": self.target.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "steps": self.steps, "target_syncs": self.target_syncs,
                    "rng": self.rng.bit_generator.state, "replay": self.buffer.state_dict()}, path)

    def load(self, path: str | Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        if (state["obs_dim"], state["action_dim"], asdict(DQNConfig(**state["config"]))) != (
                self.obs_dim, self.action_dim, asdict(self.config)):
            raise ValueError("Checkpoint dimensions or configuration do not match")
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps = state["steps"]
        self.target_syncs = state["target_syncs"]
        self.rng.bit_generator.state = state["rng"]
        self.buffer = ReplayBuffer(self.config.capacity, self.obs_dim)
        if "replay" in state:
            self.buffer.load_state_dict(state["replay"])
        else:
            import warnings
            warnings.warn("Legacy checkpoint has no replay; samples must be collected again.", stacklevel=2)


def load_agent(checkpoint: str | Path | None = None) -> DQNAgent:
    """Load an agent using the dimensions and configuration stored in a checkpoint."""
    if checkpoint is None:
        raise ValueError("A checkpoint is required")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    agent = DQNAgent(state["obs_dim"], state["action_dim"], DQNConfig(**state["config"]))
    agent.load(checkpoint)
    return agent
