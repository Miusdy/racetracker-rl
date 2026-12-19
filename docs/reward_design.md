# 奖励设计说明（`docs/reward_design.md`）

| 项目 | 内容 |
|---|---|
| 模块 | `racetrack_rl/envs/rewards.py` |
| 负责人 | 徐文杰 |
| 关联文档 | `Background.md` §4.5–§4.6、§6；`AGENTS.md` §4–§6 |
| 对应实验 | E2（DQN 无塑形，`beta=0`）与 E3（DQN 有塑形，`beta=1`） |

> 接口签名以 `docs/interfaces.md` 为唯一事实源；本文件记录奖励函数的设计动机、公式、
> 终止/超时处理、与环境的信息契约以及测试证据。

## 1. 设计目标

1. **引导有效行为**：鼓励沿赛道前进、尽快到达终点，同时惩罚撞墙/出界。
2. **保持最优策略**：势能塑形只改变学习信号，不改变最优策略，便于与无塑形基线比较样本效率。
3. **严格区分终止与超时**：`terminated` 是真正的终止状态，`truncated`（超时）仍需在 TD 目标中
   bootstrap，避免产生诱导拖延的虚假奖励。
4. **可解释、可消融**：每个分量写入 `info["reward_components"]`，便于日志、绘图与报告分析；
   塑形开关 `beta ∈ {0, 1}` 可在配置中直接切换。

## 2. 奖励公式

按 `Background.md` §4.5，每步奖励为四个分量之和：

```text
r(s, a, s') = r_alive + r_forward + r_terminal + r_shape
Phi(s)      = -d(s) / L
r_shape     = beta * (gamma * Phi(s') - Phi(s))
```

其中 `d(s)` 为沿中心线到终点的剩余距离，`L` 为赛道总长（观测中 `d(s)/L` 已归一化），
`gamma` 必须与学习器折扣因子一致，`beta ∈ {0, 1}` 为塑形开关。

### 2.1 基础分量

| 分量 | 取值 | 说明 |
|---|---|---|
| 存活奖励 `r_alive` | `+0.1` / 步 | 撞墙终止的当步不计；正常步、终点步、超时步都计 |
| 前进奖励 `r_forward` | `0.5 · (v / v_max) · cos(航向误差)` | 观测已归一化，直接取 `speed` 与 `cos` 分量 |
| 终点奖励 | `+100` | 仅 `terminated=True` 且 `info["success"]` 为真时发放 |
| 撞墙/出界惩罚 | `-10` | 仅 `terminated=True` 且非终点时发放，并终止 |
| 超时 | `0` | `truncated=True` 不发放终止奖励，按截断处理 |

`r_forward` 使用 `next_obs` 的速度与航向余弦（该步动作到达的状态），并裁剪到合理范围
（速度 `[0, 1]`、余弦 `[-1, 1]`），避免环境数值异常放大奖励。

### 2.2 势能塑形

```text
Phi(s) = -d(s) / L
r_shape(s, a, s') = beta * (gamma * Phi(s') - Phi(s))
```

势能取负的剩余距离比例：越接近终点势能越大（越接近 0），塑形奖励把"朝终点前进"的
信息前置到每一步，缓解稀疏终点奖励带来的样本效率问题。

## 3. 塑形不改变最优策略的论证

### 3.1 望远镜求和

对任意轨迹 `s_0, s_1, ..., s_T`（`s_T` 为真正终止状态，`Phi(s_T) = 0`）：

```text
sum_{t=0}^{T-1} gamma^t * (gamma * Phi(s_{t+1}) - Phi(s_t))
= gamma^T * Phi(s_T) - Phi(s_0)
= -Phi(s_0) = d(s_0) / L
```

塑形回报总和只取决于初始状态 `s_0`，与策略无关，因此不改变策略排序。

### 3.2 Q 值平移

对任意策略 `pi` 与动作 `a`：

```text
Q'_pi(s, a) = Q_pi(s, a) - Phi(s)
```

所有动作的 Q 值减去同一个与动作无关的 `Phi(s)`，`argmax` 不变。该平移关系要求
`reward.gamma == agent.gamma`；配置校验（`racetrack_rl/utils/config.py`）会拒绝二者不一致的配置。

### 3.3 单测验证

`tests/test_rewards.py::test_toy_mdp_policy_invariance_and_q_shift` 在确定性玩具 MDP 上
用价值迭代验证：有/无塑形的最优动作一致（均为"前进"），且逐动作满足
`Q'(s, a) = Q(s, a) - Phi(s)`；`test_telescoping_sum_equals_minus_phi_s0` 验证沿轨迹的
折扣塑形回报和等于 `-Phi(s_0)`。

## 4. 终止与超时的处理（关键不变量）

| 情形 | `terminated` | `truncated` | `Phi(s')` | 终止奖励 | 说明 |
|---|---|---|---|---|---|
| 正常步 | `False` | `False` | 真实值 `-d(s')/L` | 0 | 继续 bootstrap |
| 到达终点 | `True` | `False` | `0` | `+100` | 真正终止 |
| 撞墙/出界 | `True` | `False` | `0` | `-10` | 真正终止，当步不计存活奖励 |
| 超时 | `False` | `True` | **真实值 `-d(s')/L`** | 0 | **保留势能**，继续 bootstrap |
| 同时为真 | `True` | `True` | `0` | 终点/撞墙 | 按 `terminated` 处理（真正终止优先） |

**为什么超时不能把 `Phi(s')` 置零**：若把超时当作终止状态令 `Phi(s')=0`，则该步塑形奖励变为
`0 - Phi(s) = d(s)/L`，相比正确值的跳变约为 `gamma · d(s')/L`。这是一个与进度相关的正跳变，
等于给"拖到超时"发奖金，会诱导智能体绕圈或原地等待。

数值例子（`gamma=0.99, beta=1`）：

- 超时前 `d/L = 0.4`，超时后 `d'/L = 0.3`：正确 `r_shape = 0.99·(-0.3) - (-0.4) = 0.103`；
  若错误置零则为 `0.4`，凭空多出 `0.297 = gamma·0.3`。
- 原地不动直到超时（`d'=d=0.5L`）：正确 `r_shape = (1-gamma)·0.5 = 0.005`，只保留折扣带来的
  微小项；若错误置零则为 `0.5`，相当于 100 步存活奖励，明显鼓励拖延。

对应单测：`test_timeout_keeps_real_potential_and_does_not_jump`、
`test_stuck_at_timeout_has_no_large_positive_jump`、`test_terminated_takes_precedence_over_truncated`。

## 5. 与环境的信息契约

`RewardFunction` 不导入环境实现，只依赖注入的观测、五元组标志与 `info`（与 `RaceEnv` 对齐）：

- **观测布局**（`Background.md` §4.2）：`n_rays` 条射线后依次是
  `[speed, sin(航向误差), cos(航向误差), d/L, 横向偏移]`。实现用**负索引**读取尾部 5 个分量
  （`-5` 速度、`-3` 余弦、`-2` 剩余距离比例），因此与射线数量无关（5/7/11 均可）。
- **终点判定**：优先读取 `info["reached_goal"]`，兼容 `info["is_goal"]`、`info["success"]`
  （`RaceEnv` 的 `_make_info` 已提供 `success` / `terminal_reason` / `collision`）以及
  `info["outcome"] ∈ {"goal", "success", "reached"}`。
- **`info["reward_components"]`**：`compute` 返回 `(reward, components)`，并在 `info` 为
  可变字典时写入 `info["reward_components"]`；`components` 固定包含
  `alive / forward / terminal / shaping / total` 五项。
- **接口签名**：`reset(track)` 在回合开始注入赛道对象；`compute(obs, action, next_obs,
  terminated, truncated, info)` 返回 `(reward, components)`。当前奖励不直接依赖 `action`，
  签名保留动作参数是为了后续扩展（如动作惩罚/能耗项）。

## 6. 实现与配置

`racetrack_rl/envs/rewards.py`：

- `RewardConfig`（冻结 dataclass）：`alive_reward=0.1`、`forward_coef=0.5`、`goal_reward=100.0`、
  `crash_penalty=-10.0`、`shaping_beta=1.0`、`gamma=0.99`。构造时校验 `beta ∈ {0, 1}`、
  `gamma ∈ [0, 1]`、`alive_reward >= 0`。
- `RewardFunction(config=None)`：`reset(track=None)`、`compute(...)`；`beta=0` 时 `shaping`
  恒为 0，其余分量与 `beta=1` 完全一致，保证消融只改变塑形这一变量。

YAML 配置中 `reward` 段字段名与 `RewardConfig` 完全一致，可直接构造：

```yaml
seed: 0
reward:
  alive_reward: 0.1
  forward_coef: 0.5
  goal_reward: 100.0
  crash_penalty: -10.0
  shaping_beta: 1      # 1=有塑形(E3)，0=无塑形(E2)
  gamma: 0.99
env: {}
agent: {}
```

`racetrack_rl/utils/config.py` 会校验四段结构、字段类型/范围以及 `reward.gamma == agent.gamma`，
合并默认值后返回可直接使用的配置字典。

## 7. 测试证据（`tests/test_rewards.py`，12 条）

| 测试 | 验证点 |
|---|---|
| `test_non_terminal_components_and_info` | 正常步四分量数值、`total` 与 `info["reward_components"]` 写入 |
| `test_goal_terminal_reward_and_zero_potential` | 终点 `+100`、`Phi(s')=0`、存活奖励仍计 |
| `test_crash_terminal_excludes_alive_and_applies_penalty` | 撞墙 `-10`、当步不计存活、`Phi(s')=0` |
| `test_timeout_keeps_real_potential_and_does_not_jump` | 超时保留真实 `Phi(s')`、不产生 `d/L` 跳变 |
| `test_stuck_at_timeout_has_no_large_positive_jump` | 原地不动到超时仅得 `(1-gamma)·d/L` |
| `test_terminated_takes_precedence_over_truncated` | 二者同时为真按终止处理 |
| `test_beta_zero_disables_shaping` | `beta=0` 时塑形为 0 |
| `test_config_validation` | `beta`、`gamma`、`alive_reward` 非法值报错 |
| `test_reset_records_track` | `reset(track)` 注入赛道对象 |
| `test_obs_ray_count_agnostic` | 5/7/11 条射线观测结果一致 |
| `test_telescoping_sum_equals_minus_phi_s0` | 望远镜求和等于 `-Phi(s_0)` |
| `test_toy_mdp_policy_invariance_and_q_shift` | 玩具 MDP 策略不变、Q 值平移 `Q' = Q - Phi(s)` |

运行方式：`python -m pytest tests/test_rewards.py -q`。

## 8. 与实验和评测的衔接

- **E2/E3 消融**：只改 `reward.shaping_beta`（0 ↔ 1），其余超参、种子（0/1/2）、评测协议保持一致。
- **评测口径**：比较不同塑形配置时，统一使用**关闭塑形的固定评测奖励**与成功率，不直接比较
  被塑形项放大的训练回报（`Background.md` §6）。
- **日志与图表**：训练日志通过 `utils/logger.py` 记录 `episode/step/return/success/...`，
  `info["reward_components"]` 可用于误差归因（例如撞墙步的 `terminal=-10` 占比、塑形项累计值）；
  评测汇总由 `utils/metrics.py` 计算成功率与 Wilson 置信区间。

## 9. 已知边界与后续

1. `r_forward` 基于 `next_obs` 计算；若环境在终止步把速度清零（撞墙），该项会自然变为 0，
   与"撞墙当步不计前进奖励"的直觉一致，但并非额外特判。
2. `info` 缺少终点标识时，`terminated=True` 会被当作撞墙处理；环境侧必须保证终点时
   `success=True`（或提供兼容键），该约定已由 `RaceEnv` 满足。
3. 奖励函数本身无内部状态、不依赖每回合步数；若后续引入步数惩罚或动作平滑项，应在
   `RewardConfig` 中新增字段并在消融中单独说明。
4. `gamma` 以 `RewardConfig` 与 `agent.gamma` 的一致性为准；修改学习器折扣因子时必须同步
   修改 `reward.gamma`，否则塑形不再保证策略不变。
