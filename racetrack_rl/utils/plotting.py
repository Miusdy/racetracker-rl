"""实验绘图工具：从 CSV 汇总行生成学习曲线、消融对比图与多种子柱状图。

按 ``AGENTS.md`` §5/§8 与 ``Background.md`` §10：绘图前使用 Agg 后端，图保存到
``results/`` 对应实验目录；最终图表由 ``scripts/plot_results.py`` 从汇总 CSV
生成，保证报告数字与数据一致。本模块只提供纯函数式绘图，不扫描实验目录、不
导入任何环境/智能体/训练代码，便于单测与复用。

典型用法::

    rows = load_csv("results/dqn_shaping/summary.csv")
    plot_comparison([("no shaping", rows_a), ("shaping", rows_b)],
                   x="episode", y="eval_success_rate", output="curve.png")
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import matplotlib

# 绘图模块只产出文件，强制非交互后端，避免服务器无显示环境时阻塞（AGENTS.md §5）。
matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402  (必须在 use("Agg") 之后)

PathLike = Union[str, Path]
CurveSeries = Sequence[Tuple[str, Sequence[Mapping[str, Any]]]]

# 统一的出图样式，避免各绘图函数里散落魔法数字（AGENTS.md §5）。
_FIGSIZE = (8.0, 4.5)
_DPI = 150


def load_csv(path: PathLike) -> list[dict[str, str]]:
    """读取汇总 CSV，返回按表头键名的字符串字典列表。

    表头缺失、列名重复或某行字段数超出表头时抛 ``ValueError``；空文件（只有
    表头）返回空列表，由绘图函数决定是否报错。
    """
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError(f"{csv_path}: CSV 缺少表头")
        if len(set(fieldnames)) != len(fieldnames):
            raise ValueError(f"{csv_path}: CSV 表头含重复列名: {fieldnames}")
        rows: list[dict[str, str]] = []
        for idx, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"{csv_path}:{idx}: 字段数超出表头")
            rows.append({key: ("" if value is None else value) for key, value in row.items()})
    return rows


def _as_float(raw: Any, *, where: str) -> Optional[float]:
    """把单元格转成 float；空值返回 ``None``，非法数值抛 ``ValueError``。"""
    if raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{where}: 布尔值不是有效数值: {raw!r}")
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: 无法解析为数值: {raw!r}") from exc


def numeric_column(
    rows: Sequence[Mapping[str, Any]], key: str, *, skip_empty: bool = True
) -> list[float]:
    """取某列的数值序列；缺列抛 ``KeyError``，空单元格按 ``skip_empty`` 处理。"""
    values: list[float] = []
    for idx, row in enumerate(rows):
        if key not in row:
            raise KeyError(f"第 {idx} 行缺少列 {key!r}")
        value = _as_float(row[key], where=f"第 {idx} 行 {key!r}")
        if value is None:
            if skip_empty:
                continue
            raise ValueError(f"第 {idx} 行 {key!r} 为空")
        values.append(value)
    return values


def xy(
    rows: Sequence[Mapping[str, Any]], x: str, y: str
) -> Tuple[list[float], list[float]]:
    """逐行解析 x/y，跳过任一列缺失或为空的行，保持两列严格对齐。

    供 ``scripts/plot_results.py`` 与 ``scripts/ablate.py`` 复用，保证绘图、
    「首次达标回合数」等派生指标使用同一份对齐后的数据。
    """
    xs: list[float] = []
    ys: list[float] = []
    for idx, row in enumerate(rows):
        if x not in row or y not in row:
            raise KeyError(f"第 {idx} 行缺少列 {x!r} 或 {y!r}")
        xv = _as_float(row[x], where=f"第 {idx} 行 {x!r}")
        yv = _as_float(row[y], where=f"第 {idx} 行 {y!r}")
        if xv is None or yv is None:
            continue
        xs.append(xv)
        ys.append(yv)
    return xs, ys


def moving_average(values: Sequence[float], window: int = 1) -> list[float]:
    """滑动平均，输出长度与输入一致；窗口在序列起点处自动缩短。"""
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"window 必须是正整数，收到 {window!r}")
    result: list[float] = []
    for idx in range(len(values)):
        chunk = values[max(0, idx - window + 1) : idx + 1]
        result.append(sum(chunk) / len(chunk))
    return result


def threshold_crossing(
    xs: Sequence[float], ys: Sequence[float], threshold: float
) -> Optional[float]:
    """返回 ``ys`` 首次达到 ``threshold`` 时的 ``xs`` 值，未达到返回 ``None``。

    用于报告中的「达到 80% 所需回合数」（``Background.md`` §6）；不做插值，
    因此返回值始终是 CSV 中真实出现的横坐标，便于与数据核对。
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"threshold 必须是数值，收到 {threshold!r}")
    if len(xs) != len(ys):
        raise ValueError(f"xs 与 ys 长度必须一致: {len(xs)} != {len(ys)}")
    limit = float(threshold)
    for x, y in zip(xs, ys):
        if y >= limit:
            return float(x)
    return None


def plot_comparison(
    series: CurveSeries,
    *,
    x: str,
    y: str,
    output: PathLike,
    title: Optional[str] = None,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    smooth_window: int = 1,
    threshold: Optional[float] = None,
) -> Path:
    """把多组 CSV 行画在同一坐标系，返回生成的图片路径。

    ``series`` 为 ``[(标签, 行序列), ...]``；每条曲线至少要有一个有效的
    ``(x, y)`` 数据点。``threshold`` 非 ``None`` 时额外画一条水平参考线。
    """
    if not series:
        raise ValueError("series 不能为空")
    fig, ax = plt.subplots(figsize=_FIGSIZE)
    try:
        for label, rows in series:
            xs, ys = xy(rows, x, y)
            if not xs:
                raise ValueError(f"曲线 {label!r} 没有可用的 {x!r}/{y!r} 数据点")
            ys = moving_average(ys, smooth_window)
            ax.plot(xs, ys, linewidth=1.6, label=str(label))
        if threshold is not None:
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise ValueError(f"threshold 必须是数值，收到 {threshold!r}")
            ax.axhline(float(threshold), linestyle="--", linewidth=1.0,
                       color="0.45", label=f"threshold={threshold:g}")
        ax.set_xlabel(xlabel or x)
        ax.set_ylabel(ylabel or y)
        ax.set_title(title or y)
        ax.grid(alpha=0.3)
        if len(series) > 1 or threshold is not None:
            ax.legend(loc="best", fontsize="small")
        fig.tight_layout()
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=_DPI)
        return out
    finally:
        plt.close(fig)


def plot_curve(
    rows: Sequence[Mapping[str, Any]],
    *,
    x: str,
    y: str,
    output: PathLike,
    label: Optional[str] = None,
    **kwargs: Any,
) -> Path:
    """单条学习曲线的便捷封装，等价于只有一组的 :func:`plot_comparison`。"""
    return plot_comparison([(label or y, rows)], x=x, y=y, output=output, **kwargs)


def plot_seed_summary(
    groups: Sequence[Tuple[str, Mapping[str, Any]]],
    *,
    output: PathLike,
    metric: str = "success_rate",
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    threshold: Optional[float] = None,
) -> Path:
    """多种子聚合柱状图，输入为 ``(组名, aggregate_seeds 结果)`` 序列。

    从每个聚合结果读取 ``<metric>_mean`` 与 ``<metric>_std``；标准差缺省时
    不画误差棒。这样图与 ``utils/metrics.py`` 的汇总数字使用同一数据源。
    """
    if not groups:
        raise ValueError("groups 不能为空")
    mean_key = f"{metric}_mean"
    std_key = f"{metric}_std"
    labels: list[str] = []
    means: list[float] = []
    stds: list[float] = []
    for name, summary in groups:
        if mean_key not in summary:
            raise KeyError(f"组 {name!r} 缺少 {mean_key!r}")
        value = _as_float(summary[mean_key], where=f"组 {name!r} {mean_key!r}")
        if value is None:
            raise ValueError(f"组 {name!r} 的 {mean_key!r} 为空")
        std = 0.0
        if summary.get(std_key) is not None:
            parsed = _as_float(summary[std_key], where=f"组 {name!r} {std_key!r}")
            std = 0.0 if parsed is None else parsed
        labels.append(str(name))
        means.append(value)
        stds.append(std)

    fig, ax = plt.subplots(figsize=_FIGSIZE)
    try:
        positions = list(range(len(labels)))
        ax.bar(positions, means, yerr=stds, capsize=4, alpha=0.85, color="0.35")
        if threshold is not None:
            ax.axhline(float(threshold), linestyle="--", linewidth=1.0,
                       color="0.45", label=f"threshold={threshold:g}")
            ax.legend(loc="best", fontsize="small")
        ax.set_xticks(positions, labels)
        ax.set_ylabel(ylabel or metric)
        ax.set_title(title or f"{metric} across seeds")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=_DPI)
        return out
    finally:
        plt.close(fig)
