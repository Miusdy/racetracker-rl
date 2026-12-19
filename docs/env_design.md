# 环境设计文档（`envs/` 核心模块）

| 项目 | 内容 |
|---|---|
| 负责模块 | `racetrack_rl/envs/track.py`、`car.py`、`sensors.py`、`race_env.py`、`scripts/baseline_random.py` |
| 负责人 | 张天成 |
| 版本 | v1.0（2026-12-19） |
| 关联文档 | `Background.md`（总体设计）、`Roadmap.md`（排期）、`AGENTS.md`（规范） |

本文说明**方案 A 自建二维赛道环境**的几何、动力学、观测、动作、终止判定、渲染与性能特征，是环境核心模块的实现说明。接口签名以 `docs/interfaces.md`（M0 冻结后）为唯一事实源，本文与其保持一致。

---

## 1. 模块划分

| 文件 | 职责 | 主要对外对象 |
|---|---|---|
| `racetrack_rl/envs/track.py` | 赛道生成（Catmull-Rom 样条 + 等弧长重采样）、边界、投影查询、预设注册表 | `Track`、`TrackProjection`、`make_track()`、`available_tracks()`、`TRACK_SPECS`、`catmull_rom_spline()`、`resample_polyline()`、`wrap_angle()` |
| `racetrack_rl/envs/car.py` | 运动学自行车模型、速度/转向限制 | `Car`、`CarConfig`、`CarState` |
| `racetrack_rl/envs/sensors.py` | 7 射线（可配置 5/7/11）向量化求交 | `cast_rays()`、`ray_angles_deg()`、`DEFAULT_RAY_ANGLES_DEG` |
| `racetrack_rl/envs/race_env.py` | Gymnasium 环境：观测组装、动作映射、碰撞/终点/超时判定、渲染 | `RaceEnv`、`DISCRETE_ACTIONS` |
| `scripts/baseline_random.py` | E0 随机策略基线脚本 | 命令行入口 |

依赖方向严格单向：`race_env → {track, car, sensors}`。环境**不导入**任何奖励实现、智能体或训练代码；奖励对象通过 `RaceEnv(track, reward_fn, ...)` 构造参数注入。

---

## 2. 赛道几何（`track.py`）

### 2.1 生成流程

1. **控制点 → 稠密折线**：`catmull_rom_spline(control_points, samples_per_segment=24, alpha=0.5)`。采用**向心参数化**（`alpha=0.5`）的 Catmull-Rom 样条，避免均匀参数化在控制点间距不均时出现尖点或自交；两端各补一个镜像虚拟控制点，保证首尾曲线自然延伸且严格经过首尾控制点。
2. **等弧长重采样**：`resample_polyline(dense, spacing=0.25)`，按累计弧长线性插值，得到相邻点弧长间隔一致的 `centerline`（形状 `(N, 2)`），保证每步投影与射线窗口搜索的数值稳定性。
3. **边界**：用中心差分计算每个顶点的单位切向量 `tangents`，左法向量 `normals = (-ty, tx)`；左右边界为中心线沿法向偏移 `±width / 2` 的折线：`left = center + n·W/2`、`right = center − n·W/2`。
4. **坐标约定**：世界坐标系与数学坐标系一致（x 向右、y 向上），距离单位可视为“米”。**左侧横向偏移为正、右侧为负**。

`Track` 同时预计算 `boundary_a / boundary_b`（左边界线段在前、右边界线段在后），供射线求交直接切片使用。

### 2.2 投影查询 `Track.project(x, y, hint=None, window=None)`

- **全局搜索**（`window=None`，用于 `reset`）：对所有中心线段计算点到线段的最近点（向量化），取最小距离的线段。
- **局部搜索**（给出 `hint` 与 `window`，用于每步 `step`）：只在上一次线段下标 `±window`（默认 24 条，约 ±6 个世界单位）内搜索，单步复杂度与赛道长度无关。
- 返回 `TrackProjection(index, s, lateral, remaining, tangent_angle, overshoot)`：
  - `s ∈ [0, L]`：投影点沿中心线的弧长坐标；
  - `lateral`：带符号横向偏移（左正右负）；
  - `remaining = L − s`：沿中心线到终点的剩余距离（供势能 `Phi = -d/L` 使用）；
  - `overshoot`：超出起点之前或终点之后的纵向距离（走廊内为 0），用于端帽判定。

### 2.3 预设赛道

控制点经实测选取，四条赛道的长度、点数与最小转弯半径如下（`spacing = 0.25`、`width = 6.0`、半宽 3.0）：

| track_id | 难度 | 长度 L | 重采样点数 N | 最小转弯半径 | 最大曲率 | 说明 |
|---|---|---|---:|---:|---:|---|
| `straight` | 直道（夹具） | 80.00 | 321 | ∞ | 0.000 | 起终点相距 80，用于单测与冒烟 |
| `easy` | 缓弯 | 121.67 | 488 | 10.99 | 0.091 | 直道接一个左转大弯再回直 |
| `medium` | S 弯 | 147.58 | 592 | 6.20 | 0.161 | 连续反向弯道（E0 默认评测赛道） |
| `hard` | 急弯 | 175.68 | 704 | 4.61 | 0.217 | 连续紧凑组合弯道 |

道路宽度 `width=6.0`，车辆碰撞半径 `0.4`，因此车辆中心允许的最大横向偏移为 `half_width − radius = 2.6`。

**可通行性约束**：车辆满舵最小转弯半径为 `wheelbase / tan(max_steer) = 2.0`；所有弯道赛道的最小转弯半径（4.61–10.99）均大于该值并留有余量，存在可行轨迹。单测 `test_preset_tracks_are_simple_open_curves` 同时校验了预设赛道**无自交**且曲率半径满足该约束；`test_difficulty_ordering_by_curvature` 校验难度按曲率单调递增。

`make_track(track_id, width=None)` 按 `TRACK_SPECS` 构造，未知 `track_id` 抛 `KeyError`；`width` 可覆盖预设宽度。

---

## 3. 车辆运动学（`car.py`）

### 3.1 参数默认值（`CarConfig`）

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `dt` | 0.1 s | 仿真步长 |
| `v_max` | 8.0 | 最大速度（世界单位/秒；每步最多前进 0.8） |
| `accel_max` | 6.0 | 最大加速度（油门指令 × `accel_max`） |
| `brake_decel` | 10.0 | 最大减速度（刹车指令 × `brake_decel`） |
| `max_steer` | 45°（π/4） | 最大前轮转角 |
| `wheelbase` | 2.0 | 轴距 |
| `radius` | 0.4 | 碰撞圆半径 |

满舵最小转弯半径 2.0，可从静止加速到 `v_max` 约需 14 步（1.4 s）。

### 3.2 状态更新

状态为 `CarState(x, y, psi, v)`，`psi` 为世界坐标系航向角（x 轴正向为 0，逆时针为正），包裹到 `[-π, π)`。每步接收连续控制量 `(steer, longitudinal) ∈ [-1, 1]²`（越界自动裁剪）：

```text
油门/刹车： a = longitudinal · accel_max      (longitudinal ≥ 0)
           a = longitudinal · brake_decel    (longitudinal < 0)
速度：     v' = clip(v + a·dt, 0, v_max)

转向：     yaw_rate = -(v' / wheelbase) · tan(steer · max_steer)
           psi' = wrap(psi + yaw_rate·dt)

位置：     x' = x + v'·cos(psi')·dt
           y' = y + v'·sin(psi')·dt
```

约定与设计说明：

- **转向符号**：`steer < 0` 左转（航向角增大）、`steer > 0` 右转（航向角减小）、0 直行，与 `Background.md` §4.3 的动作表（动作 0 左转 `steer=-1`、动作 2 右转 `steer=+1`）一致。
- **转向随速度生效**：偏航率与 `v` 成正比，静止时无法转向；倒车不建模（`v` 下限为 0）。
- **位置积分**：用更新后的速度与航向做前向欧拉积分，全部浮点确定性计算，无随机噪声。
- `Car.reset(x, y, psi, v)` 重置位姿并把速度裁剪到 `[0, v_max]`。

---

## 4. 射线传感器与观测（`sensors.py`、`race_env.py`）

### 4.1 射线设置

- 默认 7 条射线，相对车头角度 `[-90°, -60°, -30°, 0°, 30°, 60°, 90°]`（负值偏向右侧、正值偏向左侧）。
- 通过 `ray_angles_deg` 可配置为 5 条 `[-60…60]`、11 条 `[-90…90]` 等，观测维度 `n_rays + 5`；`sensors.ray_angles_deg(n)` 提供 5/7/11 角度表。
- 最大量程 `max_range = 12.0`；未命中（含与边界平行）返回 `max_range`。

### 4.2 向量化求交

`cast_rays(origin, heading, angles_deg, max_range, segment_starts, segment_ends)` 将射线写成 `P = O + t·D`、线段写成 `Q = A + u·(B−A)`，用二维叉积一次解出全部 `(射线, 线段)` 对的交点参数：

```text
t = cross(A − O, s) / cross(D, s),    u = cross(A − O, D) / cross(D, s)
```

保留 `t ∈ [0, max_range]`、`u ∈ [0, 1]` 且非平行的有效交点，取每条射线的最小 `t`，返回 `float32` 数组。

**局部窗口加速**：`RaceEnv` 只取投影下标附近 `window = ceil((max_range + 6) / spacing) + 2` 条中心线对应的左右边界线段参与求交（默认约 ±74 个点），兼顾精度（覆盖 12 单位量程与弯道裕量）与速度。

### 4.3 观测（默认 12 维，`float32`）

| 维度 | 分量 | 归一化 | 范围 |
|---|---|---|---|
| 0–6 | 7 条射线距离 `d_i / max_range` | 除以最大量程并裁剪 | [0, 1] |
| 7 | 速度 `v / v_max` | 除以最大速度 | [0, 1] |
| 8 | 航向误差正弦 `sin(ψ − θ_t)` | 相对**最近中心线切向**的夹角 | [-1, 1] |
| 9 | 航向误差余弦 `cos(ψ − θ_t)` | 同上，与 sin 成对避免 ±π 跳变 | [-1, 1] |
| 10 | 距终点距离 `d_remaining / L` | 除以赛道总长 | [0, 1] |
| 11 | 横向偏移 `lateral / half_width` | 带符号，左正右负 | [-1, 1] |

观测空间 `Box` 的上下界与上表严格一致；每次 `step` 输出都会断言落在空间内（由单测覆盖）。观测具有平移/旋转不变性：航向误差相对赛道切向定义，射线为车体自我中心视角。

### 4.4 动作空间

- `action_mode="discrete5"`：`Discrete(5)`，动作映射常量 `DISCRETE_ACTIONS`：

| 编号 | 含义 | `steer` | `longitudinal` |
|---|---|---|---:|---:|
| 0 | 左转 | −1.0 | 0.4 |
| 1 | 直行 | 0.0 | 0.4 |
| 2 | 右转 | +1.0 | 0.4 |
| 3 | 加速 | 0.0 | 1.0 |
| 4 | 刹车 | 0.0 | −0.6 |

- `action_mode="continuous"`：`Box(-1, 1, (2,), float32)`，顺序 `(steer, longitudinal)`。
- 两种模式在环境内部都解码为同一组连续控制量 `(steer, longitudinal)`，共用一套车辆物理；非法形状、非有限值、越界动作抛 `ValueError`。离散动作须为有限整数（Python `int` 或 NumPy 整数类型，也允许单元素整数数组）；小数（如 `1.7`、`1.0`）、`NaN`/`Inf`、布尔、字符串等会在转换前被拒绝并抛 `ValueError`，不会静默截断成合法动作。

---

## 5. 终止 / 截断与信息汇总

每步将车辆新位置投影到中心线，按“车辆视为半径 `car_radius` 的圆”的碰撞模型判定：

- **在赛道内**：`|lateral| ≤ half_width − car_radius = 2.6`；
- **走廊端帽**（`overshoot > 0`）：`sqrt(lateral² + overshoot²) ≤ 2.6`。

判定顺序（互斥）：

| 条件 | 结果 | `info["terminal_reason"]` |
|---|---|---|
| 在赛道内且 `d_remaining ≤ finish_threshold (0.5)` | `terminated=True`，`success=True` | `"goal"` |
| 不在赛道内（撞墙/出界） | `terminated=True`，`collision=True` | `"crash"` |
| 步数达到 `max_steps`（默认 1000）且未终止 | `truncated=True`，`terminated=False` | `"timeout"` |
| 其他 | 继续 | `"none"` |

**关键不变量**：超时只记 `truncated`，`info["d_remaining"]` 与观测中的距终点分量保留真实正值，供奖励函数计算势能 `Phi(s')` 并在 TD 目标中继续 bootstrap；只有真正终止（到达终点或撞墙）才允许 `Phi = 0`。`RaceEnv` 自身不计算势能，但保证向奖励函数提供真实、未置零的 `d_remaining`（单测 `test_timeout_is_truncated_not_terminated_and_keeps_potential` 锁定）。

### `info` 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `step` | int | 当前回合已执行步数 |
| `track_id` / `track_length` | str / float | 当前赛道 ID 与总长 L |
| `terminal_reason` | str | `none` / `goal` / `crash` / `timeout` |
| `success` / `collision` | bool | 到达终点 / 撞墙（或出界） |
| `speed` | float | 当前速度 v（原始量纲） |
| `lateral` | float | 带符号横向偏移（左正右负，原始量纲） |
| `s` / `d_remaining` | float | 已行驶弧长 / 距终点剩余距离 |
| `prev_d_remaining` | float | 动作前一步的 `d_remaining`（便于奖励函数计算 `Phi(s)` 与 `Phi(s')`） |
| `heading_error` | float | 航向误差（弧度，包裹到 `[-π, π)`） |
| `max_lateral` | float | 允许的最大横向偏移 `half_width − radius` |
| `car_state` | tuple[4] | `(x, y, psi, v)` |
| `reward_components` | dict | 奖励函数返回的各分量（由 `step` 写入） |

奖励调用契约：`step` 中以 `(prev_obs, action, next_obs, terminated, truncated, info)` 调用 `reward_fn.compute(...) -> (reward, components)`，并把 `components` 写入 `info["reward_components"]`；每次 `reset` 调用 `reward_fn.reset(track)`。环境不依赖具体奖励类，测试与脚本用各自的最小桩即可独立运行。

### 赛道切换

`reset(options={"track_id": "easy"})` 可在回合间切换预设赛道：仅当 `track_id` 与当前赛道 `name` 不同才重建 `Track`，随后更新 `max_lateral`、清空渲染视口缓存并调用 `reward_fn.reset(track)`。未知 `track_id` 抛 `ValueError`。观测空间维度不随赛道变化，课程学习（李磊负责的 `curriculum.py`）可直接通过该选项调度。

---

## 6. 渲染

Pygame 仅在 `render()` 路径**延迟导入**（单测 `test_training_path_does_not_import_pygame` 用子进程验证训练路径不会加载 pygame），训练默认 `render_mode=None`。

- `render_mode="rgb_array"`：返回 `(720, 960, 3)` 的 `uint8` RGB 帧，不需要显示设备；
- `render_mode="human"`：Pygame 窗口，按 `render_fps=30` 限帧；
- 画面元素：路面（深灰）、白色边界、黄色中心虚线、绿色起点线、红色终点线、蓝色三角车身与车头方向线、浅蓝射线、顶部 HUD（track/step/v/d_remaining/lateral）。
- 渲染自动按赛道包围盒等比缩放并居中；`show_rays=False` 可隐藏射线；`close()` 释放显示资源。
- 无显示环境（服务器/CI）需设置 `SDL_VIDEODRIVER=dummy`、`SDL_AUDIODRIVER=dummy`、`MPLBACKEND=Agg`；测试夹具 `tests/conftest.py` 已默认设置。

---

## 7. 性能基准

在本机（Windows，Anaconda Python 3.12.7，CPU）以 `medium` 赛道循环 5000 步测得：

- **单步耗时约 0.18 ms**（含投影、7 射线求交、观测组装与 `info` 构造），满足 `Roadmap.md` 风险表“单步 ≤ 1 ms”的目标，200k 步训练的环境开销约 36 s。

---

## 8. E0 随机策略基线

脚本：`scripts/baseline_random.py`（`--track medium --episodes 100 --seeds 0,1,2`，默认即标准 3 种子 × 100 回合；每组 `(seed, episode)` 用 `numpy.random.default_rng(seed)` 独立采样离散动作，完全可复现）。

- 奖励口径：采用与 `Background.md` §4.5 一致的**无塑形**基础奖励桩（存活 +0.1、前进 `0.5·(v/vmax)·cos(误差)`、终点 +100、撞墙 −10；撞墙当步不计存活），仅用于 E0 平均回报的统计；Issue #4 的正式 `RewardFunction` 合并后可切换为正式实现重新统计。
- 产物：`results/random_baseline.csv`（逐回合：seed、episode、track_id、success、terminal_reason、steps、crash_step、total_return）与 `results/random_baseline_summary.csv`。

实测结果（`medium`，3 种子 × 100 回合）：

| 分组 | 回合数 | 成功率 | 撞墙率 | 超时率 | 平均步数 | 平均撞墙步 | 平均回报 |
|---|---:|---:|---:|---:|---:|---:|---:|
| seed=0 | 100 | 0.00% | 100.00% | 0.00% | 44.59 | 44.59 | 2.540 |
| seed=1 | 100 | 0.00% | 100.00% | 0.00% | 46.08 | 46.08 | 2.998 |
| seed=2 | 100 | 0.00% | 100.00% | 0.00% | 43.01 | 43.01 | 2.346 |
| **overall** | **300** | **0.00%** | **100.00%** | **0.00%** | **44.56** | **44.56** | **2.628** |

结论：随机策略在 S 弯上 100% 撞墙、平均约 45 步撞墙、成功率 0%，说明环境存在有效的失败信号与学习空间；`straight` 场景用于单测冒烟（全油门直行约 106 步到达终点）。

---

## 9. 测试与验证

测试位于 `tests/`（62 个用例，全部通过，约 2.5 s）：

| 文件 | 覆盖内容 |
|---|---|
| `tests/test_track.py` | 样条过控制点、等弧长重采样、直道/预设几何不变量、无自交与可通行性、难度曲率排序、投影（中心/左右符号/端帽/局部=全局） |
| `tests/test_sensors.py` | 角度表、直道几何解析解（中心/偏置/旋转车头）、未命中与量程截断、空线段与参数校验、弯道中心线有限性 |
| `tests/test_car.py` | 配置校验、满舵半径、加速到上限、刹车不倒退、转向需速度与左右方向约定、控制量裁剪、航向包裹、reset |
| `tests/test_race_env.py` | 空间与构造变体、射线数量改变维度、连续动作、参数校验、reset/step 契约与奖励注入、终点/撞墙/超时判定、超时保留真实势能、赛道切换、同种子复现、随机起点、全赛道观测越界检查、Gymnasium `check_env`、`rgb_array`/`human` 渲染、训练路径不导入 pygame |
| `tests/test_baseline_random.py` | 奖励桩分量、种子解析、抽样确定性、汇总与 CSV 输出 |

标准命令（仓库根目录）：

```powershell
# 运行全部单测
& "C:\Users\123\anaconda3\python.exe" -m pytest -q

# 无显示环境（CI/服务器）运行
$env:SDL_VIDEODRIVER="dummy"; $env:SDL_AUDIODRIVER="dummy"; $env:MPLBACKEND="Agg"
& "C:\Users\123\anaconda3\python.exe" -m pytest -q -m "not slow"

# 环境自检（M0 的 scripts/check_env.py 合并前，单测中已调用 check_env）
& "C:\Users\123\anaconda3\python.exe" -m pytest -q tests/test_race_env.py -k check_env

# 重跑 E0 随机基线
& "C:\Users\123\anaconda3\python.exe" scripts\baseline_random.py --episodes 100 --seeds 0,1,2 --track medium
```

依赖说明：本机使用 Anaconda Python 3.12.7 环境（已有 numpy 1.26.4、gymnasium 1.4.0、torch 2.9.1+cpu、matplotlib 3.9.2、PyYAML 6.0.1、tqdm、pytest 7.4.4），按 `AGENTS.md` §3.2 用 `python -m pip install "pygame>=2.5"` 补装了 pygame 2.6.1（经清华镜像源）。正式环境锁定以 `requirements.txt` 为准（由徐文杰在 PR 中维护）。

---

## 10. 与其他模块的衔接

- **奖励与评测（徐文杰）**：`RaceEnv` 只调用 `reward_fn.reset(track)` 与 `reward_fn.compute(obs, action, next_obs, terminated, truncated, info)`；`info` 中的 `d_remaining` / `prev_d_remaining` / `speed` / `heading_error` / `lateral` / `success` / `collision` 提供势能塑形所需全部原始量。`wrappers.py` 的 `RunningMeanStd` 对观测归一化时可基于当前已归一化的 12 维向量直接使用。
- **DQN 与训练（魏一凡）**：环境通过 `gymnasium.utils.env_checker.check_env`（discrete5 与 continuous 两种模式均通过）；训练 `RaceEnv(track, reward_fn, render_mode=None)` 不加载 pygame；`Continuous` 模式可直接用于 PPO（李磊）。
- **课程学习（李磊）**：`reset(options={"track_id": "straight"|"easy"|"medium"|"hard"})` 切换赛道，无需修改环境内部逻辑；四个预设按最小转弯半径 10.99 → 6.20 → 4.61 递减对应 缓弯 → S 弯 → 急弯，`straight` 作为起点阶段。
- **评测协议**：标准评测集与“未见过弯道”评测赛道尚待组长在 `track.py` 预设中补充（Roadmap W3），届时仅需在 `TRACK_SPECS` 中新增控制点并补充对应单测。

## 11. 已知限制与后续工作

1. **未见过弯道评测赛道**：当前仅 4 条预设（straight/easy/medium/hard），W3 需新增至少 1 条未参与训练的弯道赛道用于泛化评估。
2. **正式奖励未接入**：E0 使用了脚本内的无塑形奖励桩；正式 `RewardFunction` 合并后应以其为准重跑 `baseline_random.py` 的回报口径（成功率/撞墙步数不受影响）。
3. **配置文件**：`configs/env/*.yaml` 尚未创建，待 M0 的 `utils/config.py`（徐文杰）合并后按 schema 补上 `env` 段默认配置（`track_id`、`max_steps`、`ray_angles_deg`、`max_range`、`finish_threshold`、`start_jitter`）。
4. **渲染**：`human` 模式在无显示设备下需 `SDL_VIDEODRIVER=dummy`；录制 GIF 可由外部调用 `rgb_array` 帧序列完成（可选依赖 `imageio`）。
5. **数值**：转向采用前向欧拉积分，步长 0.1 s；如需更平滑的高速表现可评估中点积分，但需重新跑通全部几何/轨迹相关单测。
