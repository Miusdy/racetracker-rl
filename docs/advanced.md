# 进阶模块：表格 QL、课程学习、PPO 与 CarRacing

本文档对应 `Roadmap.md` 中李磊负责的进阶模块（P0 对照实验 + P1/P2 选做），记录实现、配置、运行方式与实验结果。

## 1. 表格 Q-learning 对照（E1）

- 实现：`racetrack_rl/agents/tabular_q.py`（`StateDiscretizer` 状态离散化、`TabularQAgent` 在线 Q-learning）
- 训练入口：`scripts/train_tabular.py`
- 配置：`configs/tabular.yaml`
- 状态空间统计：`scripts/state_space_stats.py`

默认配置使用 3 条射线 × 4 桶、速度 4 桶、航向 5 桶、距离 5 桶，共 6400 个离散状态。

```bash
python scripts/train_tabular.py \
  --config configs/tabular.yaml \
  --seeds 0 1 2 \
  --output-dir results/tabular_ql \
  --checkpoint-dir checkpoints/tabular_ql
```

结果（`results/tabular_ql/`）：

| 指标 | 数值 |
|---|---|
| 成功率（3 种子均值 ± 标准差） | **90.33% ± 3.86%**（0.85 / 0.94 / 0.92） |
| 平均回报 | 180.82 |
| 状态数 | 6400 |

## 2. 课程学习（E4）

- 实现：`racetrack_rl/curriculum.py`（`CurriculumConfig`、`CurriculumManager`）
- 实验编排：`scripts/run_curriculum_experiment.py`
- 配置：`configs/curriculum.yaml`（课程学习）、`configs/dqn_hard.yaml`（直接训练）
- 阶段：`straight -> easy -> medium -> hard`，按评估成功率晋级（默认阈值 0.8，连续 2 次评估）

```bash
python scripts/run_curriculum_experiment.py \
  --curriculum-config configs/curriculum.yaml \
  --direct-config configs/dqn_hard.yaml \
  --output-dir results/curriculum \
  --seeds 0 1 2
```

结果（`results/curriculum/`，3 种子 × 40k 步，最终 100 回合评测）：

| 模式 | 成功率均值 ± 标准差 | 达到 80% 所需步数（各种子） |
|---|---|---|
| 课程学习 | **94.67% ± 7.54%** | 未达到 / 32000 / 36000 |
| 直接训练（hard） | **100% ± 0%** | 4000 / 8000 / 4000 |

在当前 40k 步预算下，直接训练收敛更快；课程学习在部分种子上未能稳定迁移到 hard 阶段，报告中将作为课程调度的边界案例讨论。

## 3. 连续动作 PPO（E6 / P1）

- 实现：`racetrack_rl/agents/ppo.py`（Actor-Critic、GAE、clipped surrogate、熵正则）、`racetrack_rl/models/actor_critic.py`
- 训练入口：`scripts/train_ppo.py`
- 配置：
  - `configs/ppo.yaml`：Pendulum-v1 冒烟配置
  - `configs/ppo_race.yaml`：自建赛道 medium 连续动作正式配置（3 种子）

```bash
# Pendulum 冒烟
python scripts/train_ppo.py --config configs/ppo.yaml --seed 0 \
  --output-dir runs/ppo-pendulum --checkpoint-dir checkpoints/ppo

# E6：自建赛道连续动作 PPO，3 种子
python scripts/train_ppo.py --config configs/ppo_race.yaml --seeds 0 1 2 \
  --output-dir results/ppo_continuous --checkpoint-dir checkpoints/ppo
```

结果（`results/ppo_continuous/`，3 种子 × 40960 步，最终 50 回合评测）：

| 种子 | 成功率 | 平均回报 |
|---|---|---|
| 0 | 100% | 212.26 |
| 1 | 100% | 211.44 |
| 2 | 100% | 213.14 |
| 汇总 | **100%** | **212.28 ± 0.69** |

训练脚本使用独立评估环境（`eval_env`），避免评估回合重置训练环境导致后续训练步状态错乱；GAE 仅屏蔽 `terminated`，超时截断继续 bootstrap。

## 4. CarRacing 适配与 CNN-DQN（E7 / P2）

- 适配器：`racetrack_rl/envs/carracing_adapter.py`（自动探测 `CarRacing-v3` / `CarRacing-v2`、图像 resize 到 84×84、可选离散 5 动作）
- 网络：`racetrack_rl/models/cnn_q.py`（小型 CNN Q 网络）
- 训练入口：`scripts/train_carracing.py`
- 配置：`configs/carracing.yaml`

依赖（Box2D 为可选条件依赖）：

```bash
python -m pip install "gymnasium[box2d]"
```

```bash
python scripts/train_carracing.py \
  --config configs/carracing.yaml --seed 0 \
  --output-dir results/carracing/seed_0 \
  --checkpoint-dir checkpoints/carracing
```

脚本自动使用 CUDA（可用时），保存训练曲线 `summary.csv` / `curve.png`、`eval.json`、`config.yaml` 与 CNN 权重。

结果（`results/carracing/`，3 种子 × 10000 步，最终 10 回合评测）：

| 种子 | 平均回报 | 最终 loss |
|---|---|---|
| 0 | -90.07 | 0.0665 |
| 1 | -14.63 | 0.0290 |
| 2 | -85.53 | 0.0371 |
| 汇总 | **-63.41 ± 34.54** | - |

说明：P2 为进阶选做项，目标是平均回合奖励 ≥ 80；当前 10000 步小规模训练未达到目标，主要受限于像素输入下样本效率与训练步数。P2 不阻塞 P0 验收，后续可通过增加训练步数、图像预处理/帧堆叠、优先经验回放等改进。

## 5. 与主线模块的集成

- 进阶实验统一通过 `scripts/common.py` 的 `build_env` / `evaluate_policy` 使用团队 `RaceEnv`、`RewardFunction` 与评测口径（关闭塑形 `total - shaping`）。
- 评测日志字段与 `racetrack_rl/utils/logger.py` 的约定一致，结果目录遵循 `config.yaml`、`summary.csv`、`curve.png`、`eval.json` 约定。
- 详细接口契约见 `docs/interfaces.md`，实验矩阵与验收标准见 `Roadmap.md`。
