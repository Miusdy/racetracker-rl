# 接口契约（唯一事实源）

本文件是 `Background.md` §5 与 `AGENTS.md` §4 接口约定的落地版本。修改接口必须单独开 PR，同步更新本文件，并获得所有受影响模块 owner 批准。

## 1. 环境接口 `RaceEnv`

位置：`racetrack_rl/envs/race_env.py`

```python
RaceEnv(
    track: Track | str | None = None,
    reward_fn: Any = None,              # 必填，需实现 reset(track) 与 compute(...)
    action_mode: str = "discrete5",     # "discrete5" | "continuous"
    render_mode: str | None = None,     # None | "human" | "rgb_array"
    *,
    track_id: str = "straight",         # straight / easy / medium / hard
    max_steps: int = 1000,
    ray_angles_deg: Any = None,         # 默认 7 条：[-90, -60, -30, 0, 30, 60, 90]
    max_range: float = 12.0,
    finish_threshold: float = 0.5,
    car_config: CarConfig | None = None,
    start_jitter: float = 0.0,
    projection_window: int = 24,
    render_size: tuple[int, int] = (960, 720),
    show_rays: bool = True,
)
```

- `reset(seed=None, options=None) -> (obs, info)`
  - `options={"track_id": "hard"}` 可在回合间切换赛道；未知选项忽略。
  - `seed` 通过 `gym.Env.np_random` 控制起点抖动等随机性。
- `step(action) -> (obs, reward, terminated, truncated, info)`
  - 必须在 `reset()` 之后调用；回合结束后需先 `reset()`，否则抛 `RuntimeError`。
  - `terminated=True`：到达终点（`success=True`）或撞墙/出界（`collision=True`）。
  - `truncated=True`：达到 `max_steps` 超时，不是任务失败终止。
  - 离散动作非法（小数、NaN/Inf、越界、错误类型/形状）抛 `ValueError`，不推进环境状态。
- 观测：`Box(shape=(n_rays + 5,), dtype=float32)`，默认 7 射线为 12 维，全部归一化：
  - `n_rays` 条射线距离 `[0, 1]`（按 `max_range` 归一化）
  - 速度 `v / v_max`
  - 航向误差 `sin`、`cos`（相对赛道切向）
  - 距终点剩余距离 `d / L`
  - 横向偏移（带符号，除以半宽）
- 动作：
  - `discrete5`：`Discrete(5)`，0 左转、1 直行、2 右转、3 加速、4 刹车。
  - `continuous`：`Box(-1, 1, (2,), float32)`，顺序 `(steer, longitudinal)`。
- `info` 至少包含：`step`、`track_id`、`track_length`、`terminal_reason`、`success`、`collision`、`speed`、`lateral`、`s`、`d_remaining`、`prev_d_remaining`、`heading_error`、`max_lateral`、`car_state`；奖励函数会写入 `reward_components`。

## 2. 奖励接口 `RewardFunction`

位置：`racetrack_rl/envs/rewards.py`

```python
RewardConfig(
    alive_reward: float = 0.1,
    forward_coef: float = 0.5,
    goal_reward: float = 100.0,
    crash_penalty: float = -10.0,
    shaping_beta: float = 1.0,   # 0 或 1
    gamma: float = 0.99,         # 必须与 agent.gamma 一致
)

RewardFunction(config: RewardConfig | None = None)
  reset(track: Any = None) -> None
  compute(obs, action, next_obs, terminated, truncated, info) -> (reward, components)
```

- `components` 含 `alive`、`forward`、`terminal`、`shaping`、`total`，并写入 `info["reward_components"]`。
- 公式：`r = alive + forward + terminal + beta * (gamma * Phi(s') - Phi(s))`，`Phi(s) = -d(s)/L`。
- `terminated=True` 时 `Phi(s') = 0`；`truncated=True` 时保留真实 `Phi(s')` 并继续 bootstrap，禁止把超时当终止并把势能置零。
- 二者同时为真时按 `terminated` 处理。

## 3. 智能体接口

所有智能体遵循 `Agent` 协议：`act(obs, explore=True)`、`observe(transition)`、`update()`、`save(path)`、`load(path)`。

### 3.1 DQN

位置：`racetrack_rl/agents/dqn.py`、`racetrack_rl/agents/replay_buffer.py`

```python
Transition(obs, action, reward, next_obs, terminated, truncated=False)

DQNConfig(
    gamma=0.99, learning_rate=3e-4, batch_size=64, capacity=100_000,
    target_interval=1000, epsilon_start=1.0, epsilon_end=0.05,
    epsilon_decay_steps=20_000, warmup=1000, hidden=(128, 128),
    double_dqn=True, loss="huber",   # "huber" | "mse"
)
DQNConfig.from_schema(agent: dict) -> DQNConfig

DQNAgent(obs_dim: int, action_dim: int, config: DQNConfig | None = None,
         seed: int = 0, device: str = "cpu")
  act(obs: np.ndarray, explore: bool = True) -> int
  observe(transition: Transition) -> None
  update() -> dict[str, float] | None   # {"loss", "q_mean", "target_syncs"}
  save(path) / load(path)
```

- 目标值 `td_targets` 仅屏蔽 `terminated`，`truncated` 继续 bootstrap。
- checkpoint 保存网络、优化器、步数、探索 RNG、回放缓冲数据与采样 RNG；`load_agent(checkpoint)` 供 `scripts/evaluate.py --agent-spec` 使用。

### 3.2 表格 Q-learning

位置：`racetrack_rl/agents/tabular_q.py`

```python
TabularQConfig(alpha=0.1, gamma=0.99, epsilon_start=1.0, epsilon_end=0.05,
               epsilon_decay_steps=20000, seed=0)
TabularQAgent(...)  # act / observe / update / save / load
StateDiscretizer   # 射线索引、射线/速度/航向/距离分桶
```

### 3.3 PPO

位置：`racetrack_rl/agents/ppo.py`、`racetrack_rl/models/actor_critic.py`

```python
PPOConfig(obs_dim, act_dim, hidden_sizes=(64, 64), lr=3e-4, gamma=0.99,
          gae_lambda=0.95, clip_coef=0.2, ent_coef=0.0, vf_coef=0.5,
          max_grad_norm=0.5, n_steps=1024, epochs=10, minibatch_size=64, seed=0)
PPOConfig.from_dict(data) -> PPOConfig

PPOAgent(obs_dim=None, act_dim=None, config=None, seed=None)
  act(obs, explore=True) -> np.ndarray
  observe(transition: dict | Transition) -> None   # obs/reward/next_obs/terminated/truncated
  update() -> dict | None   # actor_loss, value_loss, entropy, clip_fraction, approx_kl
  save(path) / load(path)

compute_gae(rewards, values, terminated, next_values, gamma, gae_lambda)
```

- GAE 仅屏蔽 `terminated`；`truncated` 保留 bootstrap。

## 4. 课程接口

位置：`racetrack_rl/curriculum.py`

```python
CurriculumConfig(stages=["straight", "easy", "medium", "hard"],
                 success_threshold=0.8, min_evals_per_stage=2,
                 min_episodes_per_stage=0)
CurriculumConfig.from_dict(data) -> CurriculumConfig

CurriculumManager(config=None, stages=None, success_threshold=None,
                  min_evals_per_stage=None, min_episodes_per_stage=None)
  select(episode: int, eval_stats=None) -> str   # 当前阶段 track_id
  update(eval_stats) -> bool                     # 是否晋级
  current_track_id / current_stage / history
```

## 5. 配置 schema

位置：`racetrack_rl/utils/config.py`

```python
load_config(path) -> dict
resolve_config(raw, *, source="<mapping>") -> dict
validate_config(cfg, *, source="<config>") -> None
ConfigError(ValueError)
```

- 顶层必须且只能包含 `seed`、`reward`、`env`、`agent` 四段。
- `reward`：`alive_reward`、`forward_coef`、`goal_reward`、`crash_penalty`、`shaping_beta`（0/1）、`gamma`。
- `env`：`track_id`、`action_mode`（`discrete5`/`continuous`）、`max_steps`、`n_rays`（奇数 ≥ 3）、`render_mode`（`None`/`human`/`rgb_array`）；可选 `id`、`factory`、`curriculum_factory`（非空字符串或 `null`）。
- `agent`：`name`、`lr`、`gamma`、`batch_size`、`buffer_capacity`、`target_update_steps`、`eps_start`、`eps_end`、`eps_decay_steps`、`warmup_steps`、`hidden_sizes`（正整数列表）、`loss`（`huber`/`mse`）。
- 必须满足 `reward.gamma == agent.gamma`，否则势能塑形不保持最优策略。
- `load_config` 会合并默认值并做类型/范围校验。

## 6. 日志与评测工厂约定

- 日志：`racetrack_rl/utils/logger.py` 的 `MetricsLogger(log_dir, fieldnames=None, *, filename="metrics")` 同时写 CSV 与 JSONL；训练默认字段见 `TRAIN_LOG_FIELDS`。
- 评测 `scripts/evaluate.py`：
  - `--env-spec module:attr` 默认 `scripts.train:make_env`，工厂签名为 `env_factory(seed=<int>)`，返回 Gymnasium 五元组环境。
  - `--agent-spec module:attr` 默认 `racetrack_rl.agents.dqn:load_agent`，工厂签名为 `agent_factory(checkpoint=<str|None>)`，返回带 `act(obs, explore=False)` 的智能体。
  - 评测回报统一使用关闭塑形口径：若 `info["reward_components"]` 含 `total` 与 `shaping`，按 `total - shaping` 累加。

## 7. 不变量

- 环境模块不导入任何智能体/训练代码；智能体不依赖具体环境类。
- 观测与网络输入统一 `float32`；随机性通过 `utils/seed.py`。
- `terminated` 与 `truncated` 严格区分；`truncated` 在 TD/GAE 目标中继续 bootstrap。
- `info["reward_components"]` 必须包含各奖励分量。
- 修改接口必须单独开 PR 并更新本文件。
