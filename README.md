# racetrack-rl — 二维赛道赛车强化学习

本项目是《强化学习（原理与实践）》期末综合实践（选题一：二维赛道赛车）的完整实现，涵盖自建二维赛道环境、奖励设计（含势能塑形）、DQN / 表格 QL / PPO 等算法、课程学习、固定评测协议、多种子实验与可复现结果。

目标：控制一辆赛车在带弯道的二维赛道上尽快到达终点，全程不偏离赛道、不撞墙。主线方案使用低维射线观测 + DQN，核心验收指标为 DQN 在标准评测集上到达终点成功率 ≥ 80%（≥100 回合、3 个种子）。

## 核心特性

- **自建 2D 赛道环境**（`racetrack_rl/envs/`）
  - 4 种难度赛道：`straight`、`easy`、`medium`、`hard`
  - 运动学自行车模型、7 射线传感器、圆形碰撞检测
  - 12 维归一化观测：7 射线距离 + 速度 + 航向误差 sin/cos + 距终点距离 + 横向偏移
  - 动作空间：`Discrete(5)`（左转/直行/右转/加速/刹车）与连续 `Box(-1, 1, (2,))`（转向、纵向指令）
  - 严格区分 `terminated`（撞墙/出界/到达终点）与 `truncated`（超时）
  - 支持无显示环境运行（`render_mode=None`），可选 Pygame 渲染
- **奖励函数与势能塑形**（`racetrack_rl/envs/rewards.py`）
  - 存活奖励、前进奖励、终点奖励、撞墙惩罚
  - 势能塑形：`Phi(s) = -d(s)/L`，`r_shape = beta * (gamma * Phi(s') - Phi(s))`
  - `info["reward_components"]` 记录各分量；超时保留 `Phi(s')` 并继续 bootstrap，不产生势能跳变奖励
- **强化学习算法**
  - DQN / Double DQN（经验回放、目标网络、ε-greedy、Huber/MSE 损失、checkpoint 保存与恢复）
  - 表格 Q-learning（状态离散化、状态空间规模统计）
  - 连续动作 PPO（Actor-Critic、GAE、clipped surrogate、熵正则）
- **课程学习**（`racetrack_rl/curriculum.py`）
  - 按 `straight -> easy -> medium -> hard` 阶段推进，按评估成功率晋级
- **进阶适配**
  - CarRacing 适配器与 CNN Q 网络（依赖 Box2D；缺失时测试自动跳过）
- **评测与实验基础设施**
  - 固定评测协议（关闭塑形口径：`reward_components.total - shaping`）、多种子聚合与 Wilson 区间
  - 配置 schema 校验与默认值合并、统一随机种子、CSV/JSONL 日志、绘图与消融脚本
  - 408 项单元/集成测试（未安装 Box2D 时 CarRacing 测试自动跳过）

## 当前实验结果

以下数字来自仓库 `results/` 中已入库的汇总文件：

| 实验 | 设置 | 结果 |
|---|---|---|
| E0 随机策略基线 | 3 种子 × 100 回合 | 成功率 0%，撞墙率 100%，平均回报 2.63 |
| E1 表格 QL 对照 | 3 种子，状态数 6400 | 成功率 **90.33% ± 3.86%**（0.85 / 0.94 / 0.92），平均回报 180.82 |
| E2 DQN 无塑形 | 3 种子，各 40k 步，hard 赛道 | 成功率 **100%**，平均回报 241.22 ± 2.14，达到 80% 步数均为 4000 |
| E3 DQN 有塑形 | 3 种子，各 40k 步，hard 赛道 | 成功率 **100%**，平均回报 241.43 ± 2.06，达到 80% 步数 4000 / 8000 / 4000 |
| E4 课程学习 vs 直接训练 | 3 种子，各 40k 步，最终 100 回合评测 | 课程学习成功率 **94.67%**，直接训练 **100%**；直接训练达到 80% 所需步数更少 |
| E6 PPO 连续动作 | 3 种子，各 40960 步，medium 赛道，最终 50 回合评测 | 成功率 **100%**，平均回报 **212.28 ± 0.69** |
| E7 CarRacing CNN-DQN | 3 种子，各 10000 步，最终 10 回合评测 | 平均回报 **-63.41 ± 34.54**（目标 ≥80，尚未达标；P2 选做项） |

说明：

- E2/E3 仅切换 `reward.shaping_beta`（0 ↔ 1），其余超参、种子与评测协议一致；在当前 40k 步设置下两者均达到 100% 成功率。
- E6 为 P1 连续动作 PPO，E7 为 P2 CarRacing 适配（需要 Box2D，未安装时自动跳过）；详见 `docs/advanced.md`。
- 所有实验配置与结果目录遵循 `config.yaml`、`summary.csv`、`curve.png`、`eval.json` 约定。

## 目录结构

```text
racetrack_rl/
  envs/        track.py, car.py, sensors.py, race_env.py,
               rewards.py, wrappers.py, carracing_adapter.py
  agents/      dqn.py, replay_buffer.py, tabular_q.py, ppo.py
  models/      mlp_q.py, actor_critic.py, cnn_q.py
  utils/       config.py, logger.py, metrics.py, plotting.py, seed.py
  curriculum.py
scripts/       train.py, train_race.py, train_tabular.py, train_ppo.py,
               train_carracing.py, evaluate.py, ablate.py, baseline_random.py,
               run_curriculum_experiment.py, state_space_stats.py,
               plot_results.py, check_env.py, common.py
configs/       实验配置（dqn/, dqn_no_shaping.yaml, dqn_shaping.yaml, dqn_hard.yaml, tabular.yaml, curriculum.yaml,
               ppo.yaml, ppo_race.yaml, carracing.yaml）
results/       E0/E1/E4 结果、配置、曲线与评测 JSON
tests/         pytest 单元与集成测试
docs/          env_design.md, reward_design.md, dqn_design.md, advanced.md,
               interfaces.md, env.md
.github/       CI workflow、PR/Issue 模板与 CODEOWNERS
checkpoints/   部分基线/表格 QL checkpoint（训练产物不入库）
Background.md  项目背景与总体设计
Roadmap.md     路线图与任务分工
AGENTS.md      开发与协作规范
```

## 环境与依赖

- Python 3.10–3.12（推荐 3.11）
- 核心依赖：`numpy`、`gymnasium`、`torch`、`pygame`、`matplotlib`、`PyYAML`、`tqdm`、`pytest`
- 可选依赖（仅 CarRacing / P2）：`gymnasium[box2d]`、`Pillow`

```bash
python -m pip install -r requirements.txt
python scripts/check_env.py
```

无显示设备环境（服务器 / CI）请设置：

```bash
export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export MPLBACKEND=Agg
```

## 快速开始

### 1. 运行测试

```bash
python -m pytest -q -m "not slow"
```

当前结果：安装 Box2D 后 `408 passed`；未安装 Box2D 时 CarRacing 测试自动跳过。

### 2. DQN 训练冒烟（CartPole）

```bash
python scripts/train.py \
  --config configs/dqn/cartpole.yaml \
  --env-spec scripts.train:make_cartpole_env \
  --seed 0 --steps 200 --output runs/cartpole-smoke
```

### 3. 在自建赛道上训练 DQN

```bash
python scripts/train_race.py \
  --config configs/dqn_hard.yaml \
  --seed 0 \
  --output-dir runs/dqn-hard \
  --checkpoint-dir checkpoints/dqn
```

也可以使用 `scripts/train.py` 配合 `configs/dqn/race.yaml`（共享严格 schema）：

```bash
python scripts/train.py \
  --config configs/dqn/race.yaml \
  --seed 0 --steps 200000 --output runs/dqn-straight
```

### 4. 固定协议评测

```bash
python scripts/evaluate.py \
  --checkpoint runs/dqn-straight/best.pt \
  --env-spec scripts.train:make_env \
  --agent-spec racetrack_rl.agents.dqn:load_agent \
  --track-id straight --episodes 100 --seeds 0,1,2 \
  --out results/eval --json
```

### 5. 表格 QL 对照（E1）

```bash
python scripts/train_tabular.py \
  --config configs/tabular.yaml \
  --seeds 0 1 2 \
  --output-dir results/tabular_ql \
  --checkpoint-dir checkpoints/tabular_ql
```

状态空间规模统计：

```bash
python scripts/state_space_stats.py --rays 3 7 --bins 4 5
```

### 6. 课程学习实验（E4）

```bash
python scripts/run_curriculum_experiment.py \
  --curriculum-config configs/curriculum.yaml \
  --direct-config configs/dqn_hard.yaml \
  --output-dir results/curriculum \
  --seeds 0 1 2
```

### 7. 进阶：PPO 与 CarRacing

```bash
# PPO（Pendulum 冒烟）
python scripts/train_ppo.py \
  --config configs/ppo.yaml --seed 0 \
  --output-dir runs/ppo-pendulum --checkpoint-dir checkpoints/ppo

# E6：自建赛道连续动作 PPO（3 种子）
python scripts/train_ppo.py \
  --config configs/ppo_race.yaml --seeds 0 1 2 \
  --output-dir results/ppo_continuous --checkpoint-dir checkpoints/ppo

# E7 CarRacing（需要安装 gymnasium[box2d]，缺失时自动跳过；按种子分别运行）
python scripts/train_carracing.py \
  --config configs/carracing.yaml --seed 0 \
  --output-dir results/carracing/seed_0 --checkpoint-dir checkpoints/carracing
```

### 8. 结果绘图与消融

```bash
python scripts/plot_results.py --results-dir results
python scripts/ablate.py --help
```

## 配置说明

`configs/dqn/` 下的配置（如 `cartpole.yaml`、`race.yaml`）遵循 `racetrack_rl/utils/config.py` 的严格 schema，必须包含 `seed`、`reward`、`env`、`agent` 四个顶层段，并做默认值合并与类型/范围校验。

`configs/dqn_no_shaping.yaml`、`dqn_shaping.yaml`、`dqn_hard.yaml`、`curriculum.yaml`、`tabular.yaml`、`ppo*.yaml`、`carracing.yaml` 为实验脚本配置，包含 `training`、`curriculum`、`mode` 等扩展段，由对应训练脚本读取。

核心配置示例（严格 schema）：

```yaml
seed: 0
reward:
  alive_reward: 0.1
  forward_coef: 0.5
  goal_reward: 100.0
  crash_penalty: -10.0
  shaping_beta: 1.0
  gamma: 0.99
env:
  track_id: straight
  action_mode: discrete5
  max_steps: 1000
  n_rays: 7
  render_mode: null
agent:
  name: dqn
  lr: 0.0003
  gamma: 0.99
  batch_size: 64
  buffer_capacity: 100000
  target_update_steps: 1000
  eps_start: 1.0
  eps_end: 0.05
  eps_decay_steps: 20000
  warmup_steps: 1000
  hidden_sizes: [128, 128]
  loss: huber
```

## 设计要点

- **状态表征**：7 条自我中心射线 + 速度 + 航向误差 sin/cos + 距终点距离 + 横向偏移，全部归一化为 `float32`；航向误差相对赛道切向，避免角度跳变。
- **终止与截断**：只有 `terminated` 屏蔽 TD bootstrap；`truncated`（超时）继续 bootstrap。势能塑形在真正终止状态取 `Phi=0`，超时保留 `Phi(s')`，保证塑形不改变最优策略。
- **评测口径**：比较不同塑形配置时统一使用关闭塑形的固定评测奖励（`total - shaping`），并报告成功率、平均回报、撞墙率、超时率与 Wilson 置信区间。
- **可复现性**：统一随机种子工具 `utils/seed.py`、实验配置与日志入库、checkpoint 保存网络/优化器/探索与回放 RNG 状态。

## 文档

- [`Background.md`](Background.md)：任务背景、MDP 建模、奖励设计与系统架构
- [`Roadmap.md`](Roadmap.md)：里程碑、任务分工、实验矩阵与验收清单
- [`AGENTS.md`](AGENTS.md)：开发、测试、Git 与 PR 协作规范
- [`docs/env_design.md`](docs/env_design.md)：环境、赛道与传感器设计
- [`docs/reward_design.md`](docs/reward_design.md)：奖励函数与势能塑形说明
- [`docs/dqn_design.md`](docs/dqn_design.md)：DQN 实现、checkpoint 与运行说明
- [`docs/advanced.md`](docs/advanced.md)：表格 QL、课程学习、PPO 与 CarRacing 进阶模块
- [`docs/interfaces.md`](docs/interfaces.md)：接口契约（唯一事实源）
- [`docs/env.md`](docs/env.md)：运行环境、依赖版本与安装决策

## 已知限制与后续工作

- 实验报告待撰写；`Background.md` 要求的三问可结合 `results/` 中 E0–E7 数据完成。
- E7 CarRacing 当前 10000 步训练平均回报尚未达到 ≥80 目标，可通过增加训练步数、帧堆叠/图像预处理等方式改进；P2 不阻塞 P0 验收。
- CarRacing 依赖 `box2d`，未安装时相关测试与脚本按约定跳过，不影响主线验收。
- 训练默认 `render_mode=None`；服务器无显示环境需设置上文中的 dummy 环境变量。
