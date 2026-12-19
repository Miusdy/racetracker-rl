# DQN 实现与训练

## 实现

`DQNAgent` 使用 MLP Q 网络、经验回放、目标网络和 Adam。
默认使用 Double DQN。损失可在共享配置中选择 huber 或 mse。
目标值为 `r + gamma * (1 - terminated) * V_next`，超时截断继续 bootstrap。

checkpoint 包含网络、优化器、步数、探索及回放随机数状态和已占用的回放槽位。
`load_agent(checkpoint)` 从 checkpoint 恢复配置和维度，供评测脚本调用。
旧版无回放 checkpoint 加载时会发出警告。恢复训练会重新开始环境回合，
因此无法保证与未中断的环境轨迹完全一致。

## 运行

配置通过 `utils.config.load_config` 合并默认值并校验。
以下命令使用 CartPole 验证训练链路。

```bash
python -m pytest -q -m "not slow"
python scripts/train.py --config configs/dqn/cartpole.yaml --env-spec scripts.train:make_cartpole_env --seed 0 --steps 200 --output runs/cartpole-smoke
```

默认工厂构造 RaceEnv 并注入奖励。评测关闭塑形，训练内评测也使用
`reward_components.total - shaping` 口径。训练日志通过 MetricsLogger
写入 CSV 和 JSONL，最新评测结果写入 eval.json。

```bash
python scripts/train.py --config configs/dqn/race.yaml --seed 0 --steps 200000 --output runs/dqn-straight
python scripts/evaluate.py --checkpoint runs/dqn-straight/best.pt --env-spec scripts.train:make_env --agent-spec racetrack_rl.agents.dqn:load_agent --track-id straight
```

自定义环境通过 `--env-spec module:factory` 注入，签名为 `factory(seed=...)`。
可通过 `--curriculum-spec module:factory` 注入接受完整配置的调度器工厂。
评测应覆盖固定目标赛道。训练评估间隔和回合数可通过
`--eval-interval`、`--eval-episodes` 设置。

## 实验

E2/E3 使用相同超参、种子 0/1/2 和评测协议，仅切换 `reward.shaping_beta`
（`configs/dqn_no_shaping.yaml` 为 0，`configs/dqn_shaping.yaml` 为 1）。
结果已入库 `results/dqn_no_shaping/` 与 `results/dqn_shaping/`：3 种子最终
100 回合评测成功率均为 100%，平均回报分别为 241.22 ± 2.14 与 241.43 ± 2.06。
