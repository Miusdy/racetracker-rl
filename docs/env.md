# 运行环境与依赖记录

本文件记录项目验证与实验使用的环境、依赖版本与安装决策（`AGENTS.md` §3、`Roadmap.md` §7）。

## 1. 当前验证环境

| 项目 | 值 |
|---|---|
| 操作系统 | Linux（x86_64） |
| Conda 环境 | `deepl`（Python 3.12.16；推荐 3.11，3.10–3.12 可接受） |
| 加速设备 | NVIDIA GeForce RTX 4060 Laptop GPU，CUDA 13.2（`torch.cuda.is_available() == True`） |
| 验证时间 | 2026-12-19 |

核心依赖精确版本（与 `requirements.txt` 一致）：

| 依赖 | 版本 |
|---|---|
| numpy | 2.5.5 |
| gymnasium | 1.4.0 |
| torch | 2.16.0 |
| pygame | 2.6.1 |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.5 |
| tqdm | 4.70.2 |
| pytest | 9.2.0 |

条件/可选依赖：

| 依赖 | 版本 | 用途 |
|---|---|---|
| box2d | 2.3.10 | E7 CarRacing（P2，可选） |
| pygame-ce | 2.5.8 | `gymnasium[box2d]` 附带依赖 |
| Pillow | 13.0.0 | 图像 resize（随 matplotlib 安装） |
| pandas | 3.1.2 | 可选数据分析 |
| scipy | 1.18.1 | 可选科学计算 |

未安装：`stable-baselines3`、`tensorboard`、`imageio[ffmpeg]`。

## 2. 安装步骤

```bash
# 核心依赖（精确版本）
python -m pip install -r requirements.txt

# 可选：E7 CarRacing 依赖（不装则相关测试与脚本按约定跳过）
python -m pip install "gymnasium[box2d]"

# 环境自检
python scripts/check_env.py
```

无显示设备（服务器/CI）需要设置：

```bash
export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export MPLBACKEND=Agg
```

## 3. 安装决策记录

- 核心 8 项依赖在 `deepl` 中已存在且满足版本约束，直接复用，未重装或降级。
- 未修改共享环境的已有包版本；未引入重型依赖或改变锁定版本。
- E7 CarRacing 按 `AGENTS.md` §3.2 在核心达标后安装：`gymnasium[box2d]` 在 Python 3.12 下解析为 `box2d==2.3.10`（manylinux cp312 wheel）与 `pygame-ce>=2.1.3`，安装成功。
- `torch` 使用环境内现有版本；`scripts/train_carracing.py` 会自动选择 CUDA（可用时）否则回退 CPU。
- 随机种子统一通过 `racetrack_rl/utils/seed.py` 设置。

## 4. 自检结果

`python scripts/check_env.py` 汇总：`ok=13 warn=1 error=0 missing=0`（`warn=1` 为 Python 3.12 非推荐版本 3.11，但属于可接受范围）。

测试命令与结果：

```bash
python -m pytest -q -m "not slow"
```

安装 Box2D 后，CarRacing 相关测试不再跳过。
