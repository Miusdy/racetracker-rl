#!/usr/bin/env python3
"""固定评测协议：跑若干回合，产出 ``eval.json`` 与 ``summary.csv``。

按 ``Background.md`` §6 评测协议：最终在标准赛道与预留未见弯道上各评估 100
回合、3 个种子，报告成功率（含 Wilson 区间）、回报、步数、撞墙率与横向偏差。
比较不同塑形配置时统一使用「关闭塑形的固定评测奖励」：若
``info["reward_components"]`` 含 ``total`` 与 ``shaping``，则评测回报按
``total - shaping`` 累加，避免直接比较被塑形项放大的训练回报。

横向偏差优先取 ``info`` 中的 ``lateral`` / ``lateral_offset`` /
``lateral_deviation``，否则回退到观测最后一维（``Background.md`` §4.2 的
横向偏移分量）。若环境包了 ``ObsNormWrapper``，观测已被归一化，应由环境工厂
在 ``info`` 中提供上述键，否则该指标记为 ``None``。

按 ``Background.md`` §8「禁止跨模块直接 import 具体实现」，环境与智能体通过
``module:factory`` 规格字符串在运行时加载，脚本顶层不导入任何他人模块：

用法::

    python scripts/evaluate.py --checkpoint checkpoints/best.pt --episodes 100 \\
        --env-spec racetrack_rl.envs.race_env:make_env \\
        --agent-spec racetrack_rl.agents.dqn:load_agent --seeds 0,1,2 \\
        --out results/eval --json

    # 标准赛道 + 预留未见弯道两组评测
    python scripts/evaluate.py --checkpoint checkpoints/best.pt --episodes 100 \\
        --track-ids straight,easy --out results/eval --json

工厂约定：``env_factory(seed=<int>)`` 返回满足 Gymnasium 五元组接口的环境；
``agent_factory(checkpoint=<str|None>)`` 返回带 ``act(obs, explore=False)``
的智能体。二者都通过关键字调用，便于用合成实现做单测。
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from racetrack_rl.utils.logger import MetricsLogger  # noqa: E402
from racetrack_rl.utils.metrics import (  # noqa: E402
    aggregate_seeds,
    evaluate_episodes,
)

# 评测日志字段：与 utils/metrics.evaluate_episodes 的输入契约一致。
EVAL_LOG_FIELDS: tuple[str, ...] = (
    "episode", "seed", "return", "success", "steps", "crashed",
    "mean_abs_lateral", "max_abs_lateral", "track_id",
)

# 多种子聚合的键：显式包含撞墙率与横向偏差（Background.md §6 要求报告）。
AGGREGATE_KEYS: tuple[str, ...] = (
    "success_rate", "mean_return", "mean_steps", "crash_rate",
    "mean_abs_lateral", "max_abs_lateral",
)

_LATERAL_KEYS = ("lateral", "lateral_offset", "lateral_deviation")

DEFAULT_ENV_SPEC = "racetrack_rl.envs.race_env:make_env"
DEFAULT_AGENT_SPEC = "racetrack_rl.agents.dqn:load_agent"

_GOAL_KEYS = ("reached_goal", "is_goal", "success")
_GOAL_OUTCOMES = frozenset({"goal", "success", "reached", "finished"})
_CRASH_OUTCOMES = frozenset({"crash", "collision", "out_of_bound", "off_track"})


def load_factory(spec: str) -> Callable[..., Any]:
    """把 ``module:attr`` 规格解析为可调用对象；``attr`` 可含点号。"""
    if not isinstance(spec, str) or spec.count(":") != 1:
        raise ValueError(f"工厂规格必须是 'module:attr' 形式，收到 {spec!r}")
    module_name, attr_path = (part.strip() for part in spec.split(":"))
    if not module_name or not attr_path:
        raise ValueError(f"工厂规格必须是 'module:attr' 形式，收到 {spec!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f"无法导入工厂模块 {module_name!r}: {exc}") from exc
    obj: Any = module
    for part in attr_path.split("."):
        if not part:
            raise ValueError(f"工厂规格含空的属性段: {spec!r}")
        try:
            obj = getattr(obj, part)
        except AttributeError as exc:
            raise ValueError(
                f"工厂模块 {module_name!r} 中没有属性 {attr_path!r}: {exc}"
            ) from exc
    if not callable(obj):
        raise ValueError(f"工厂 {spec!r} 不是可调用对象")
    return obj


def parse_seeds(text: str) -> tuple[int, ...]:
    """解析 ``"0,1,2"`` 形式的种子列表，拒绝重复与非负整数以外的值。"""
    parts = [part.strip() for part in str(text).split(",")]
    if not parts or any(not part for part in parts):
        raise ValueError(f"seeds 不能含空项，收到 {text!r}")
    seeds: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as exc:
            raise ValueError(f"seeds 必须是整数，收到 {part!r}") from exc
        if value < 0 or str(value) != part:
            raise ValueError(f"seeds 必须是非负十进制整数，收到 {part!r}")
        seeds.append(value)
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds 不能重复，收到 {text!r}")
    return tuple(seeds)


def unshaped_reward(reward: float, info: Mapping[str, Any]) -> float:
    """返回「关闭塑形」口径的单步奖励。

    ``info["reward_components"]`` 同时含 ``total`` 与 ``shaping`` 时扣除塑形项
    （等价地把 ``beta`` 置 0）；否则原样返回环境奖励。仅当两个字段都具备时才
    改写，避免环境 info 契约不完整时静默改变评测口径。
    """
    value = float(reward)
    components = info.get("reward_components") if isinstance(info, Mapping) else None
    if isinstance(components, Mapping) and "total" in components and "shaping" in components:
        try:
            return float(components["total"]) - float(components["shaping"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"reward_components 的 total/shaping 不是数值: {components!r}") from exc
    return value


def _goal_from_info(info: Mapping[str, Any]) -> Optional[bool]:
    for key in _GOAL_KEYS:
        if key in info:
            return bool(info[key])
    outcome = info.get("outcome")
    if isinstance(outcome, str):
        lowered = outcome.lower()
        if lowered in _GOAL_OUTCOMES:
            return True
        if lowered in _CRASH_OUTCOMES:
            return False
    return None


def _crashed(info: Mapping[str, Any]) -> bool:
    if "crashed" in info:
        return bool(info["crashed"])
    outcome = info.get("outcome")
    return isinstance(outcome, str) and outcome.lower() in _CRASH_OUTCOMES


def episode_success(
    info: Mapping[str, Any], terminated: bool, truncated: bool
) -> bool:
    """判定回合是否到达终点；``truncated``（超时）不算成功。"""
    goal = _goal_from_info(info)
    if goal is not None:
        return bool(goal) and not truncated
    return bool(terminated) and not truncated and not _crashed(info)


def lateral_abs(obs: Any, info: Mapping[str, Any]) -> Optional[float]:
    """返回当前步的横向偏差绝对值；无法获取时返回 ``None``。

    优先读 ``info`` 中的横向键（未归一化的真实值），否则回退到观测最后一维。
    """
    for key in _LATERAL_KEYS:
        if key in info:
            try:
                return abs(float(info[key]))
            except (TypeError, ValueError):
                return None
    try:
        values = np.asarray(obs, dtype=np.float32).ravel()
    except (TypeError, ValueError):
        return None
    if values.size == 0:
        return None
    return abs(float(values[-1]))


def run_episode(
    env: Any,
    agent: Any,
    *,
    seed: int,
    episode: int,
    max_steps: Optional[int] = None,
    track_id: Optional[str] = None,
) -> dict[str, Any]:
    """跑一个完整回合，返回一行评测记录。"""
    kwargs: dict[str, Any] = {"seed": seed}
    if track_id is not None:
        kwargs["options"] = {"track_id": track_id}
    obs, info = env.reset(**kwargs)
    info = info if isinstance(info, Mapping) else {}

    total_return = 0.0
    steps = 0
    done = False
    last_info: Mapping[str, Any] = info
    laterals: list[float] = []
    terminated = truncated = False
    while not done:
        action = agent.act(obs, explore=False)
        obs, reward, terminated, truncated, info = env.step(action)
        info = info if isinstance(info, Mapping) else {}
        total_return += unshaped_reward(reward, info)
        steps += 1
        last_info = info
        deviation = lateral_abs(obs, info)
        if deviation is not None:
            laterals.append(deviation)
        done = bool(terminated) or bool(truncated)
        if max_steps is not None and steps >= max_steps:
            truncated = True
            done = True

    return {
        "episode": episode,
        "seed": seed,
        "return": total_return,
        "success": episode_success(last_info, bool(terminated), bool(truncated)),
        "steps": steps,
        "crashed": _crashed(last_info),
        "mean_abs_lateral": (sum(laterals) / len(laterals)) if laterals else None,
        "max_abs_lateral": max(laterals) if laterals else None,
        "track_id": track_id,
    }


def evaluate(
    env_factory: Callable[..., Any],
    agent_factory: Callable[..., Any],
    *,
    episodes: int = 100,
    seeds: Sequence[int] = (0,),
    out_dir: Path | str = "results/eval",
    checkpoint: Optional[str] = None,
    max_steps: Optional[int] = None,
    track_id: Optional[str] = None,
    track_ids: Optional[Sequence[str]] = None,
    env_spec: str = "",
    agent_spec: str = "",
) -> dict[str, Any]:
    """执行完整评测，写 ``eval.json`` / ``summary.csv`` / ``summary.jsonl``。

    ``track_ids`` 给出多条赛道（如标准赛道 + 预留未见弯道）时，逐条赛道分别
    汇总到 ``report["tracks"]``；顶层 ``seeds`` / ``aggregate`` 保留**第一条
    赛道**的结果，便于与单赛道调用保持一致。
    """
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError(f"episodes 必须是正整数，收到 {episodes!r}")
    seed_tuple = tuple(seeds)
    if not seed_tuple:
        raise ValueError("seeds 不能为空")
    if track_ids is not None:
        tracks: tuple[Optional[str], ...] = tuple(track_ids)
        if not tracks or any(not isinstance(t, str) or not t.strip() for t in tracks):
            raise ValueError(f"track_ids 必须是非空字符串序列，收到 {track_ids!r}")
    else:
        tracks = (track_id,)

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    track_reports: list[dict[str, Any]] = []

    with MetricsLogger(directory, fieldnames=EVAL_LOG_FIELDS, filename="summary") as logger:
        for current_track in tracks:
            seed_summaries: list[dict[str, Any]] = []
            for seed in seed_tuple:
                env = env_factory(seed=seed)
                agent = agent_factory(checkpoint=checkpoint)
                records: list[dict[str, Any]] = []
                try:
                    for episode in range(episodes):
                        record = run_episode(
                            env, agent, seed=seed, episode=episode,
                            max_steps=max_steps, track_id=current_track,
                        )
                        records.append(record)
                        logger.log(record)
                finally:
                    close = getattr(env, "close", None)
                    if callable(close):
                        close()
                seed_summaries.append({"seed": seed, "summary": evaluate_episodes(records)})

            # 显式包含 crash_rate 与横向偏差：Background.md §6 要求报告，
            # 而 aggregate_seeds 的默认 keys 不含这些项。
            aggregate = aggregate_seeds(
                [item["summary"] for item in seed_summaries], keys=AGGREGATE_KEYS
            )
            track_reports.append({
                "track_id": current_track,
                "seeds": seed_summaries,
                "aggregate": aggregate,
            })

    primary = track_reports[0]
    report: dict[str, Any] = {
        "protocol": {
            "episodes": episodes,
            "seeds": list(seed_tuple),
            "reward": "unshaped: total - shaping from info.reward_components when available",
            "checkpoint": checkpoint,
            "max_steps": max_steps,
            "track_id": primary["track_id"],
            "track_ids": [item["track_id"] for item in track_reports],
            "env_spec": env_spec,
            "agent_spec": agent_spec,
        },
        "seeds": primary["seeds"],
        "aggregate": primary["aggregate"],
        "tracks": track_reports,
        "files": {
            "eval_json": str(directory / "eval.json"),
            "summary_csv": str(directory / "summary.csv"),
            "summary_jsonl": str(directory / "summary.jsonl"),
        },
    }
    (directory / "eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="按固定评测协议评估策略")
    parser.add_argument("--checkpoint", default=None, help="策略权重路径")
    parser.add_argument("--episodes", type=int, default=100, help="每种子的评测回合数")
    parser.add_argument("--seeds", default="0,1,2", help="逗号分隔的种子")
    parser.add_argument("--env-spec", default=DEFAULT_ENV_SPEC,
                        help="环境工厂规格 module:attr")
    parser.add_argument("--agent-spec", default=DEFAULT_AGENT_SPEC,
                        help="智能体工厂规格 module:attr")
    parser.add_argument("--out", default="results/eval", help="输出目录")
    parser.add_argument("--max-steps", type=int, default=None, help="单回合步数上限（保险）")
    parser.add_argument("--track-id", default=None, help="通过 reset(options=...) 指定赛道")
    parser.add_argument("--track-ids", default=None,
                        help="逗号分隔的多条赛道（标准赛道 + 预留未见弯道），优先于 --track-id")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args(argv)

    try:
        seeds = parse_seeds(args.seeds)
        track_ids = None
        if args.track_ids is not None:
            track_ids = [part.strip() for part in args.track_ids.split(",")]
        env_factory = load_factory(args.env_spec)
        agent_factory = load_factory(args.agent_spec)
        report = evaluate(
            env_factory, agent_factory, episodes=args.episodes, seeds=seeds,
            out_dir=args.out, checkpoint=args.checkpoint,
            max_steps=args.max_steps, track_id=args.track_id,
            track_ids=track_ids,
            env_spec=args.env_spec, agent_spec=args.agent_spec,
        )
    except (ValueError, TypeError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for item in report["tracks"]:
            rate = item["aggregate"].get("success_rate_mean")
            lateral = item["aggregate"].get("mean_abs_lateral_mean")
            text = (
                f"track: {item['track_id']}\n"
                f"episodes: {report['protocol']['episodes']} x "
                f"{len(report['protocol']['seeds'])} seeds\n"
                f"success_rate_mean: {'n/a' if rate is None else f'{rate:.4f}'}\n"
                f"mean_abs_lateral: {'n/a' if lateral is None else f'{lateral:.4f}'}"
            )
            print(text)
        print(f"eval_json: {report['files']['eval_json']}")
        print(f"summary_csv: {report['files']['summary_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
