"""Evaluation metrics and confidence intervals."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def success_rate(successes: Iterable[bool | int]) -> float:
    values = [bool(x) for x in successes]
    return float(sum(values) / len(values)) if values else 0.0


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def summarize_episodes(
    returns: Iterable[float],
    successes: Iterable[bool],
    lengths: Iterable[int] | None = None,
) -> dict[str, float]:
    ret = np.asarray(list(returns), dtype=np.float64)
    suc = np.asarray([bool(x) for x in successes], dtype=np.float64)
    n = len(ret)
    summary: dict[str, float] = {
        "episodes": float(n),
        "success_rate": float(suc.mean()) if n else 0.0,
        "mean_return": float(ret.mean()) if n else 0.0,
        "std_return": float(ret.std()) if n else 0.0,
    }
    if n:
        lo, hi = wilson_interval(int(suc.sum()), n)
        summary["success_ci_low"] = lo
        summary["success_ci_high"] = hi
    if lengths is not None:
        arr = np.asarray(list(lengths), dtype=np.float64)
        summary["mean_length"] = float(arr.mean()) if len(arr) else 0.0
    return summary
