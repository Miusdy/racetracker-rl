"""Train/evaluate CNN-DQN on CarRacing (P2, optional; skips cleanly without Box2D)."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import write_json, load_config, save_config, plot_result_dir  # noqa: E402
from racetrack_rl.envs.carracing_adapter import detect_carracing_id, make_carracing  # noqa: E402
from racetrack_rl.models.cnn_q import CNNQNetwork  # noqa: E402
from racetrack_rl.utils.seed import seed_everything as set_seed  # noqa: E402


def _box2d_available() -> bool:
    return importlib.util.find_spec("Box2D") is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/carracing.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default="results/carracing")
    parser.add_argument("--checkpoint-dir", default="checkpoints/carracing")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 0))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, output_dir / "config.yaml")

    if not _box2d_available() or detect_carracing_id() is None:
        report = {
            "experiment": "E7_carracing",
            "status": "skipped",
            "reason": "Box2D/CarRacing dependency is not installed; P2 is optional and does not block P0.",
        }
        write_json(report, output_dir / "eval.json")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_cfg = cfg.get("env", {})
    agent_cfg = cfg.get("agent", {})
    train_cfg = cfg.get("training", {})
    env = make_carracing(
        render_mode=None,
        image_size=int(env_cfg.get("image_size", 84)),
        discrete=bool(env_cfg.get("discrete", True)),
    )
    n_actions = int(env.action_space.n)
    q_net = CNNQNetwork(n_actions).to(device)
    target_net = CNNQNetwork(n_actions).to(device)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=float(agent_cfg.get("lr", 3e-4)))
    gamma = float(agent_cfg.get("gamma", 0.99))
    batch_size = int(agent_cfg.get("batch_size", 32))
    capacity = min(int(agent_cfg.get("buffer_capacity", 20000)), 2000)
    buffer: deque[tuple[Any, ...]] = deque(maxlen=capacity)
    rng = np.random.default_rng(seed)
    epsilon = float(agent_cfg.get("epsilon_start", 1.0))
    eps_end = float(agent_cfg.get("epsilon_end", 0.1))
    eps_decay = int(agent_cfg.get("epsilon_decay_steps", 20000))
    total_steps = int(train_cfg.get("total_steps", 10000))

    def greedy_action(frame: Any) -> int:
        with torch.no_grad():
            frame_t = torch.as_tensor(np.array(frame, dtype=np.uint8, copy=True), dtype=torch.uint8, device=device)
            return int(q_net(frame_t).argmax(dim=1).item())

    obs, _ = env.reset(seed=seed)
    losses: list[float] = []
    curve_rows: list[dict[str, Any]] = []
    episode_return = 0.0
    for step in range(1, total_steps + 1):
        epsilon = max(eps_end, 1.0 - (1.0 - eps_end) * step / max(eps_decay, 1))
        if rng.random() < epsilon:
            action = int(rng.integers(n_actions))
        else:
            action = greedy_action(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        episode_return += float(reward)
        buffer.append((obs, action, float(reward), next_obs, bool(terminated)))
        obs = next_obs
        if terminated or truncated:
            curve_rows.append({"seed": seed, "step": step, "return": round(episode_return, 4)})
            episode_return = 0.0
            obs, _ = env.reset(seed=seed + step)
        if len(buffer) >= batch_size:
            batch = [buffer[i] for i in rng.integers(0, len(buffer), batch_size)]
            obs_b = torch.as_tensor(np.asarray([b[0] for b in batch]), dtype=torch.uint8, device=device)
            act_b = torch.as_tensor([b[1] for b in batch], dtype=torch.int64, device=device)
            rew_b = torch.as_tensor([b[2] for b in batch], dtype=torch.float32, device=device)
            next_b = torch.as_tensor(np.asarray([b[3] for b in batch]), dtype=torch.uint8, device=device)
            done_b = torch.as_tensor([b[4] for b in batch], dtype=torch.float32, device=device)
            q = q_net(obs_b).gather(1, act_b.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                next_actions = q_net(next_b).argmax(dim=1, keepdim=True)
                next_q = target_net(next_b).gather(1, next_actions).squeeze(1)
                target = rew_b + gamma * next_q * (1.0 - done_b)
            loss = nn.functional.smooth_l1_loss(q, target)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
            optimizer.step()
            losses.append(float(loss.item()))
            if step % 500 == 0:
                target_net.load_state_dict(q_net.state_dict())

    eval_episodes = int(train_cfg.get("final_eval_episodes", 10))
    returns: list[float] = []
    for ep in range(eval_episodes):
        obs, _ = env.reset(seed=seed * 1000 + ep)
        done = False
        total = 0.0
        while not done:
            action = greedy_action(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = bool(terminated or truncated)
        returns.append(total)
    env.close()
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(q_net.state_dict(), checkpoint_dir / f"carracing_seed_{seed}.pt")
    report = {
        "experiment": "E7_carracing",
        "status": "completed",
        "seed": seed,
        "total_steps": total_steps,
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "std_return": float(np.std(returns)) if returns else 0.0,
        "final_loss": float(np.mean(losses[-100:])) if losses else 0.0,
        "target_mean_return": 80.0,
    }
    write_json(report, output_dir / "eval.json")
    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["seed", "step", "return"])
        writer.writeheader()
        for row in curve_rows:
            writer.writerow(row)
    try:
        plot_result_dir(output_dir)
    except Exception as exc:  # pragma: no cover
        print(f"warning: plotting failed: {exc}")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
