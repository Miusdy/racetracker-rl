"""Proximal Policy Optimization (PPO) agent for continuous actions."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..models.actor_critic import ActorCritic
from ..utils.seed import seed_everything


@dataclass
class PPOConfig:
    obs_dim: int = 0
    act_dim: int = 1
    hidden_sizes: tuple[int, ...] = (64, 64)
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_steps: int = 1024
    epochs: int = 10
    minibatch_size: int = 64
    seed: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PPOConfig":
        data = dict(data or {})
        if "hidden_sizes" in data and data["hidden_sizes"] is not None:
            data["hidden_sizes"] = tuple(int(h) for h in data["hidden_sizes"])
        known = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


def compute_gae(
    rewards: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    terminated: Sequence[bool] | np.ndarray,
    next_values: Sequence[float] | np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation.

    Only ``terminated`` masks the bootstrap term; ``truncated`` timeouts keep
    bootstrapping from ``next_values``.
    """
    rewards_arr = np.asarray(rewards, dtype=np.float64)
    values_arr = np.asarray(values, dtype=np.float64)
    terminated_arr = np.asarray(terminated, dtype=np.float64)
    next_values_arr = np.asarray(next_values, dtype=np.float64)
    t_len = len(rewards_arr)
    advantages = np.zeros(t_len, dtype=np.float64)
    last_gae = 0.0
    for t in reversed(range(t_len)):
        mask = 1.0 - terminated_arr[t]
        delta = rewards_arr[t] + gamma * next_values_arr[t] * mask - values_arr[t]
        last_gae = delta + gamma * gae_lambda * mask * last_gae
        advantages[t] = last_gae
    returns = advantages + values_arr
    return advantages.astype(np.float32), returns.astype(np.float32)


class PPOAgent:
    """On-policy PPO agent with clipped surrogate objective and GAE."""

    def __init__(
        self,
        obs_dim: int | None = None,
        act_dim: int | None = None,
        config: PPOConfig | None = None,
        seed: int | None = None,
    ) -> None:
        if config is None:
            config = PPOConfig(
                obs_dim=int(obs_dim or 0),
                act_dim=int(act_dim or 1),
                seed=int(seed or 0),
            )
        else:
            if obs_dim is not None:
                config.obs_dim = int(obs_dim)
            if act_dim is not None:
                config.act_dim = int(act_dim)
            if seed is not None:
                config.seed = int(seed)
        if config.obs_dim <= 0 or config.act_dim <= 0:
            raise ValueError("obs_dim and act_dim must be positive")
        self.config = config
        seed_everything(config.seed)
        self.model = ActorCritic(
            config.obs_dim, config.act_dim, hidden_sizes=config.hidden_sizes
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr, eps=1e-5)
        self.rng = np.random.default_rng(config.seed)
        self.device = torch.device("cpu")
        self._last: dict[str, Any] | None = None
        self._clear_buffer()
        self.update_count = 0
        self.last_update_stats: dict[str, float] = {}

    def _clear_buffer(self) -> None:
        self.obs_buf: list[np.ndarray] = []
        self.action_buf: list[np.ndarray] = []
        self.log_prob_buf: list[float] = []
        self.value_buf: list[float] = []
        self.reward_buf: list[float] = []
        self.terminated_buf: list[bool] = []
        self.truncated_buf: list[bool] = []
        self.next_obs_buf: list[np.ndarray] = []

    def buffer_size(self) -> int:
        return len(self.reward_buf)

    def is_ready(self) -> bool:
        return len(self.reward_buf) >= self.config.n_steps

    def act(self, obs: np.ndarray, explore: bool = True) -> np.ndarray:
        info = self.model.act_with_info(obs, deterministic=not explore)
        self._last = {
            "obs": np.asarray(obs, dtype=np.float32).copy(),
            "raw_action": info["raw_action"],
            "log_prob": info["log_prob"],
            "value": info["value"],
        }
        return np.asarray(info["action"], dtype=np.float32)

    def observe(self, transition: Any) -> None:
        if self._last is None:
            raise RuntimeError("observe() called before act()")
        if isinstance(transition, dict):
            reward = float(transition["reward"])
            terminated = bool(transition.get("terminated", False))
            truncated = bool(transition.get("truncated", False))
            next_obs = np.asarray(
                transition.get("next_obs", transition.get("next_state")), dtype=np.float32
            )
            raw_action = transition.get("raw_action", self._last["raw_action"])
            log_prob = float(transition.get("log_prob", self._last["log_prob"]))
            value = float(transition.get("value", self._last["value"]))
            obs = np.asarray(transition.get("obs", self._last["obs"]), dtype=np.float32)
        elif isinstance(transition, (tuple, list)):
            if len(transition) == 5:
                obs, action, reward, next_obs, terminated = transition
                truncated = False
            elif len(transition) >= 6:
                obs, action, reward, next_obs, terminated, truncated = transition[:6]
            else:
                raise ValueError("unsupported transition format")
            obs = np.asarray(obs, dtype=np.float32)
            raw_action = np.asarray(action, dtype=np.float32)
            reward = float(reward)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            terminated = bool(terminated)
            truncated = bool(truncated)
            log_prob = float(self._last["log_prob"]) if np.allclose(obs, self._last["obs"]) else 0.0
            value = float(self._last["value"]) if np.allclose(obs, self._last["obs"]) else 0.0
        else:
            raise TypeError(f"unsupported transition type {type(transition)!r}")

        self.obs_buf.append(obs)
        self.action_buf.append(np.asarray(raw_action, dtype=np.float32).reshape(-1))
        self.log_prob_buf.append(float(log_prob))
        self.value_buf.append(float(value))
        self.reward_buf.append(float(reward))
        self.terminated_buf.append(terminated)
        self.truncated_buf.append(truncated)
        self.next_obs_buf.append(np.asarray(next_obs, dtype=np.float32))

    def update(self) -> dict[str, float] | None:
        if not self.is_ready():
            return None
        cfg = self.config
        obs = torch.as_tensor(np.asarray(self.obs_buf), dtype=torch.float32)
        actions = torch.as_tensor(np.asarray(self.action_buf), dtype=torch.float32)
        old_log_probs = torch.as_tensor(np.asarray(self.log_prob_buf), dtype=torch.float32)
        old_values = np.asarray(self.value_buf, dtype=np.float64)
        rewards = np.asarray(self.reward_buf, dtype=np.float64)
        terminated = np.asarray(self.terminated_buf, dtype=np.float64)
        next_obs = torch.as_tensor(np.asarray(self.next_obs_buf), dtype=torch.float32)
        with torch.no_grad():
            _, next_values = self.model.distribution(next_obs)
            next_values = next_values.squeeze(-1).cpu().numpy().astype(np.float64)
        advantages_np, returns_np = compute_gae(
            rewards, old_values, terminated, next_values, cfg.gamma, cfg.gae_lambda
        )
        advantages = torch.as_tensor(advantages_np, dtype=torch.float32)
        returns = torch.as_tensor(returns_np, dtype=torch.float32)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n = len(rewards)
        batch_size = max(1, min(int(cfg.minibatch_size), n))
        actor_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        clip_fracs: list[float] = []
        approx_kls: list[float] = []

        self.model.train()
        for _ in range(int(cfg.epochs)):
            permutation = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = torch.as_tensor(permutation[start : start + batch_size], dtype=torch.long)
                new_log_probs, entropy, values = self.model.evaluate_actions(
                    obs[idx], actions[idx]
                )
                log_ratio = new_log_probs - old_log_probs[idx]
                ratio = torch.exp(log_ratio)
                adv_b = advantages[idx]
                surrogate1 = ratio * adv_b
                surrogate2 = (
                    torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * adv_b
                )
                actor_loss = -torch.min(surrogate1, surrogate2).mean()
                value_loss = nn.functional.mse_loss(values, returns[idx])
                entropy_mean = entropy.mean()
                loss = actor_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy_mean

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    actor_losses.append(float(actor_loss.item()))
                    value_losses.append(float(value_loss.item()))
                    entropies.append(float(entropy_mean.item()))
                    clip_fracs.append(float((torch.abs(ratio - 1.0) > cfg.clip_coef).float().mean().item()))
                    approx_kls.append(float(((ratio - 1.0) - log_ratio).mean().item()))

        self.update_count += 1
        stats = {
            "actor_loss": float(np.mean(actor_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_fraction": float(np.mean(clip_fracs)),
            "approx_kl": float(np.mean(approx_kls)),
        }
        self.last_update_stats = stats
        self._clear_buffer()
        self._last = None
        return stats

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model.state_dict(),
            "config": asdict(self.config),
            "update_count": self.update_count,
        }
        torch.save(payload, p)

    def load(self, path: str | Path) -> "PPOAgent":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.update_count = int(payload.get("update_count", 0))
        return self
