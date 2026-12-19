#!/usr/bin/env python3
"""从 ``results/`` 的汇总 CSV 生成实验图表（AGENTS.md §8、Background.md §10）。

用法::

    python scripts/plot_results.py --results-dir results
    python scripts/plot_results.py --results-dir results --metric eval_success_rate \
        --x episode --threshold 0.8 --smooth 5 --json
    python scripts/plot_results.py --results-dir results --out-dir /tmp/figs --strict

约定：
- 递归发现 ``results-dir`` 下的 ``*.csv``；每个含 ``--x`` 与 ``--metric`` 列的
  CSV 生成一条曲线 PNG，多个 CSV 额外生成 ``comparison.png``。
- ``--out-dir`` 默认 ``<results-dir>/figures``，其内的 CSV 会被排除，避免自产
  文件被再次当作输入。
- ``--threshold`` 画水平参考线并记录「首次达标回合数」（不插值，取真实 x）。
- ``--json`` 输出机器可读清单，供 CI/报告脚本消费；``--strict`` 下存在被跳过
  的 CSV 也视为失败。

退出码：0 表示至少生成一张图且（非 strict 时）无致命错误；1 表示无输入或
strict 模式下有跳过项。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

# 以脚本方式直接运行时，仓库根不在 sys.path，需要把根加入以导入 racetrack_rl。
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from racetrack_rl.utils import plotting  # noqa: E402

DEFAULT_X = "episode"
DEFAULT_METRIC = "eval_success_rate"


def discover_csvs(results_dir: Path, *, exclude_dir: Optional[Path] = None) -> list[Path]:
    """返回按路径排序的 CSV 列表；排除 ``exclude_dir`` 子树。"""
    root = Path(results_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"结果目录不存在: {root}")
    excluded = Path(exclude_dir).resolve() if exclude_dir is not None else None
    paths: list[Path] = []
    for path in sorted(root.rglob("*.csv")):
        resolved = path.resolve()
        if excluded is not None and (resolved == excluded or excluded in resolved.parents):
            continue
        paths.append(resolved)
    return paths


def curve_label(csv_path: Path, results_dir: Path) -> str:
    """用相对路径（去掉扩展名）生成稳定且不冲突的曲线标签。"""
    relative = Path(csv_path).resolve().relative_to(Path(results_dir).resolve())
    return "_".join(relative.with_suffix("").parts)


def generate(
    results_dir: Path,
    out_dir: Optional[Path] = None,
    *,
    x: str = DEFAULT_X,
    metric: str = DEFAULT_METRIC,
    smooth: int = 1,
    threshold: Optional[float] = None,
    strict: bool = False,
) -> dict[str, Any]:
    """扫描结果目录、生成曲线与对比图，返回可序列化的报告字典。"""
    root = Path(results_dir).resolve()
    figures = (Path(out_dir) if out_dir is not None else root / "figures").resolve()
    report: dict[str, Any] = {
        "results_dir": str(root),
        "out_dir": str(figures),
        "x": x,
        "metric": metric,
        "smooth": smooth,
        "threshold": threshold,
        "curves": [],
        "comparison": None,
        "skipped": [],
        "ok": False,
    }
    csv_paths = discover_csvs(root, exclude_dir=figures)
    valid: list[tuple[str, list[dict[str, str]]]] = []

    for csv_path in csv_paths:
        label = curve_label(csv_path, root)
        try:
            rows = plotting.load_csv(csv_path)
            xs, ys = plotting.xy(rows, x, metric)
        except (KeyError, ValueError) as exc:
            report["skipped"].append({"csv": str(csv_path), "reason": str(exc)})
            continue
        if not xs:
            report["skipped"].append(
                {"csv": str(csv_path), "reason": f"无有效的 {x}/{metric} 数据点"}
            )
            continue

        # 「首次达标回合数」基于原始 CSV 数值，与报告数字一致；--smooth 只影响绘图。
        crossing = (
            plotting.threshold_crossing(xs, ys, threshold)
            if threshold is not None
            else None
        )
        png = figures / f"{label}_curve.png"
        plotting.plot_curve(
            rows, x=x, y=metric, output=png, label=label,
            title=f"{label}: {metric}", smooth_window=smooth,
            threshold=threshold,
        )
        report["curves"].append({
            "label": label,
            "csv": str(csv_path),
            "points": len(xs),
            "crossing": crossing,
            "png": str(png),
        })
        valid.append((label, rows))

    if len(valid) >= 2:
        comparison = figures / "comparison.png"
        plotting.plot_comparison(
            valid, x=x, y=metric, output=comparison,
            title=f"{metric} comparison", smooth_window=smooth,
            threshold=threshold,
        )
        report["comparison"] = str(comparison)

    report["ok"] = bool(report["curves"]) and not (strict and report["skipped"])
    return report


def _text_summary(report: dict[str, Any]) -> str:
    lines = [
        f"results_dir: {report['results_dir']}",
        f"out_dir:     {report['out_dir']}",
        f"metric:     {report['metric']} (x={report['x']}, smooth={report['smooth']})",
        f"curves:     {len(report['curves'])}",
        f"comparison:  {report['comparison'] or 'none'}",
        f"skipped:    {len(report['skipped'])}",
    ]
    for curve in report["curves"]:
        crossing = curve["crossing"]
        suffix = "not reached" if crossing is None else f"crossing={crossing:g}"
        lines.append(f"  - {curve['label']}: {curve['points']} points, {suffix}")
    for item in report["skipped"]:
        lines.append(f"  ! {item['csv']}: {item['reason']}")
    lines.append("status: " + ("ok" if report["ok"] else "failed"))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="从 results/ 的汇总 CSV 生成实验图表"
    )
    parser.add_argument("--results-dir", default="results", help="汇总 CSV 根目录")
    parser.add_argument("--out-dir", default=None, help="图片输出目录（默认 <results-dir>/figures）")
    parser.add_argument("--x", default=DEFAULT_X, help="横坐标列名")
    parser.add_argument("--metric", default=DEFAULT_METRIC, help="纵坐标列名")
    parser.add_argument("--smooth", type=int, default=1, help="滑动平均窗口")
    parser.add_argument("--threshold", type=float, default=None,
                        help="达标参考线，并记录首次达标横坐标")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--strict", action="store_true", help="存在被跳过的 CSV 时返回 1")
    args = parser.parse_args(argv)

    try:
        report = generate(
            args.results_dir, args.out_dir, x=args.x, metric=args.metric,
            smooth=args.smooth, threshold=args.threshold, strict=args.strict,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(_text_summary(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
