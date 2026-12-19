"""评测指标聚合：成功率、Wilson 置信区间、多种子均值与标准差。

按 ``Background.md`` §6 评测协议：报告成功率（可附 Wilson 置信区间）、
平均完成时间/步数、撞墙率等；多种子结果给均值与波动。
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence, Tuple


def success_rate(successes: int, n: int) -> float:
    """计算成功率；``successes`` 必须在 ``[0, n]`` 内。"""
    if isinstance(successes, bool) or not isinstance(successes, int):
        raise ValueError(f"successes 必须是整数，收到 {successes!r}")
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"n 必须是整数，收到 {n!r}")
    if n <= 0:
        raise ValueError(f"n 必须为正整数，收到 {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes={successes} 必须在 [0, {n}] 内")
    return successes / n


def wilson_interval(
    successes: int, n: int, z: float = 1.96
) -> Tuple[float, float]:
    """二项成功率的 Wilson 置信区间（默认 95% 置信水平）。"""
    if isinstance(z, bool) or not isinstance(z, (int, float)) or z <= 0:
        raise ValueError(f"z 必须为正数，收到 {z!r}")
    p = success_rate(successes, n)
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = float(z) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    low = max(0.0, center - half)
    high = min(1.0, center + half)
    return low, high


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    """返回样本均值与样本标准差（ddof=1）；单元素的标准差为 0。"""
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("values 不能为空")
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(variance)


def evaluate_episodes(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """汇总一组评测回合。

    每条回合记录必须包含 ``success``（bool）与 ``return``（数值）；
    可选包含 ``steps``（数值）、``crashed``（bool）、``mean_abs_lateral`` 与
    ``max_abs_lateral``（数值，横向偏差，``Background.md`` §6 要求报告）。
    缺少可选字段时对应汇总值为 ``None``。
    """
    if not episodes:
        raise ValueError("episodes 不能为空")

    successes = 0
    returns: list[float] = []
    steps: list[float] = []
    crashes = 0
    mean_laterals: list[float] = []
    max_laterals: list[float] = []
    has_steps = True
    has_crashed = True
    has_mean_lateral = True
    has_max_lateral = True

    for idx, episode in enumerate(episodes):
        if not isinstance(episode, Mapping):
            raise ValueError(f"episodes[{idx}] 必须是映射")
        for key in ("success", "return"):
            if key not in episode:
                raise ValueError(f"episodes[{idx}] 缺少必需字段 {key!r}")
        if bool(episode["success"]):
            successes += 1
        returns.append(float(episode["return"]))
        if "steps" in episode:
            steps.append(float(episode["steps"]))
        else:
            has_steps = False
        if "crashed" in episode:
            if bool(episode["crashed"]):
                crashes += 1
        else:
            has_crashed = False
        for key, bucket, flag in (
            ("mean_abs_lateral", mean_laterals, "mean"),
            ("max_abs_lateral", max_laterals, "max"),
        ):
            value = episode.get(key)
            if value is None:
                if flag == "mean":
                    has_mean_lateral = False
                else:
                    has_max_lateral = False
            else:
                bucket.append(float(value))

    n = len(episodes)
    ci_low, ci_high = wilson_interval(successes, n)
    mean_return, std_return = mean_std(returns)
    return {
        "n_episodes": n,
        "successes": successes,
        "success_rate": successes / n,
        "success_ci_low": ci_low,
        "success_ci_high": ci_high,
        "mean_return": mean_return,
        "std_return": std_return,
        "mean_steps": (sum(steps) / n) if has_steps else None,
        "crash_rate": (crashes / n) if has_crashed else None,
        # 横向偏差：回合均值的平均与回合最大值的最大（任一回合缺字段则整体为 None）
        "mean_abs_lateral": (
            sum(mean_laterals) / len(mean_laterals) if has_mean_lateral else None
        ),
        "max_abs_lateral": max(max_laterals) if has_max_lateral else None,
    }


def aggregate_seeds(
    summaries: Sequence[Mapping[str, Any]],
    keys: Sequence[str] = ("success_rate", "mean_return", "mean_steps"),
) -> dict[str, Any]:
    """把多个种子的评测汇总聚合成均值与标准差。

    对每个 ``key`` 输出 ``<key>_mean`` 与 ``<key>_std``；若所有种子中该键都
    缺失或为 ``None`` 则跳过（例如未记录 ``mean_steps`` 时）。
    """
    if not summaries:
        raise ValueError("summaries 不能为空")
    for idx, summary in enumerate(summaries):
        if not isinstance(summary, Mapping):
            raise ValueError(f"summaries[{idx}] 必须是映射")
    result: dict[str, Any] = {"n_seeds": len(summaries)}
    for key in keys:
        values = [
            float(summary[key])
            for summary in summaries
            if summary.get(key) is not None
        ]
        if not values:
            continue
        mean, std = mean_std(values)
        result[f"{key}_mean"] = mean
        result[f"{key}_std"] = std
    return result
