#!/usr/bin/env python3
"""消融实验编排：生成变体配置/可复现命令，并汇总已有实验结果与图。

按 ``AGENTS.md`` §8「一次只调一个变量」与 ``Background.md`` §6 评测协议，本脚本
一次只改变一个配置字段（默认 ``reward.shaping_beta`` 的 0/1 开关），为每个
变体 × 种子生成配置与命令清单；汇总阶段读取 ``scripts/evaluate.py`` 产出的
``eval.json`` 与训练曲线 CSV，输出 ``ablation.json``、``ablation_summary.csv``
以及可照敲的绘图命令（曲线图统一由 ``scripts/plot_results.py`` 生成），
并计算「达到 80% 所需回合数」。

脚本不导入、也不执行环境/智能体/训练模块：命令仅作为文本写入
``commands.json``，由实验负责人照单执行。

用法::

    # 生成 E2/E3 塑形消融配置（3 种子）
    python scripts/ablate.py --variable reward.shaping_beta --values 0,1 \\
        --seeds 0,1,2 --out results/ablation --json

    # 结果回传后汇总
    python scripts/ablate.py --results-dir results/ablation \\
        --metric eval_success_rate --threshold 0.8 --json
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import yaml  # noqa: E402

from racetrack_rl.utils import config as config_utils  # noqa: E402
from racetrack_rl.utils import plotting  # noqa: E402
from racetrack_rl.utils.metrics import evaluate_episodes  # noqa: E402

DEFAULT_VARIABLE = "reward.shaping_beta"
DEFAULT_VALUES = "0,1"
DEFAULT_X = "episode"
DEFAULT_METRIC = "eval_success_rate"

SUMMARY_FIELDS = (
    "variant", "source", "n_seeds", "success_rate_mean", "success_rate_std",
    "mean_return_mean", "crash_rate", "crossing",
)


def _parse_seeds(text: str) -> tuple[int, ...]:
    """解析 ``"0,1,2"``；与 ``scripts/evaluate.py`` 口径一致，脚本间零耦合。"""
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


def _slug(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z._-]+", "_", str(text)).strip("_") or "variant"


def _relative_display(out_dir: Path | str) -> str:
    """把输出目录归一为相对路径文本，避免把本机绝对路径写进可复现清单。"""
    candidate = Path(out_dir)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(_REPO_ROOT).as_posix()
        except ValueError:
            return candidate.name or "results"
    return candidate.as_posix().rstrip("/")


def _repo_relative(path: Path | str, root: Path, display_root: str) -> str:
    """把结果目录内的绝对路径转换成相对文本，保证入库文件不含个人路径。"""
    candidate = Path(path).resolve()
    try:
        return f"{display_root}/{candidate.relative_to(root).as_posix()}"
    except ValueError:
        return _relative_display(path)


def _parse_value(text: str) -> Any:
    """用 YAML 解析变体取值，使 0/1/0.5/true/straight 等保留正确类型。"""
    return yaml.safe_load(text.strip())


def _set_path(cfg: dict[str, Any], path: Sequence[str], value: Any) -> None:
    node: dict[str, Any] = cfg
    for key in path[:-1]:
        if key not in node or not isinstance(node[key], dict):
            raise ValueError(f"变量路径 {'.'.join(path)} 中的 {key!r} 不是配置段")
        node = node[key]
    leaf = path[-1]
    if leaf not in node:
        raise ValueError(f"变量路径 {'.'.join(path)} 中的 {leaf!r} 不是已有配置字段")
    node[leaf] = value


def build_variants(
    base_config: Mapping[str, Any], variable: str, values: Sequence[Any]
) -> list[dict[str, Any]]:
    """基于完整配置构造单变量变体列表，逐个经 ``validate_config`` 校验。"""
    path = [part.strip() for part in str(variable).split(".")]
    if not path or any(not part for part in path):
        raise ValueError(f"variable 必须是点分配置路径，收到 {variable!r}")
    if not values:
        raise ValueError("values 不能为空")

    variants: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in values:
        cfg = copy.deepcopy(dict(base_config))
        _set_path(cfg, path, value)
        config_utils.validate_config(cfg, source=f"variant {variable}={value!r}")
        name = _slug(f"{path[-1]}_{value}")
        if name in seen:
            raise ValueError(f"变体名冲突: {name!r}，请检查 --values")
        seen.add(name)
        variants.append({
            "name": name,
            "variable": ".".join(path),
            "value": value,
            "config": cfg,
        })
    return variants


def write_variants(
    variants: Sequence[Mapping[str, Any]],
    seeds: Sequence[int],
    out_dir: Path | str,
) -> dict[str, Any]:
    """写出每个变体×种子的 YAML 配置与命令清单，不执行任何命令。"""
    if not variants:
        raise ValueError("variants 不能为空")
    if not seeds:
        raise ValueError("seeds 不能为空")
    root = Path(out_dir).resolve()
    # 命令文本只写相对路径，避免把本机绝对路径写进可复现清单（AGENTS.md §5）。
    display_root = _relative_display(out_dir)
    configs_dir = root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for variant in variants:
        name = str(variant["name"])
        variant_dir = configs_dir / name
        variant_dir.mkdir(parents=True, exist_ok=True)
        seed_entries = []
        for seed in seeds:
            cfg = copy.deepcopy(dict(variant["config"]))
            cfg["seed"] = int(seed)
            config_utils.validate_config(cfg, source=f"{name}/seed_{seed}")
            path = variant_dir / f"seed_{seed}.yaml"
            path.write_text(
                yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                encoding="utf-8",
            )
            config_arg = f"{display_root}/configs/{name}/seed_{seed}.yaml"
            eval_out = f"{display_root}/{name}/seed_{seed}"
            # checkpoint 路径为约定占位：train.py 的实际产物路径需要实验负责人核对。
            checkpoint = f"checkpoints/{name}/seed_{seed}/best.pt"
            seed_entries.append({
                "seed": int(seed),
                "config": config_arg,
                "commands": [
                    f"python scripts/train.py --config {config_arg} --seed {seed}",
                    "python scripts/evaluate.py --episodes 100 "
                    f"--checkpoint {checkpoint} --seeds {seed} --out {eval_out}",
                ],
            })
        entries.append({
            "name": name,
            "variable": variant["variable"],
            "value": variant["value"],
            "seeds": seed_entries,
        })

    commands_path = root / "commands.json"
    report = {
        "out_dir": display_root,
        "n_variants": len(entries),
        "seeds": list(seeds),
        "variants": entries,
        "files": {"commands": f"{display_root}/commands.json"},
    }
    commands_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _episode_records(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """把 CSV 字符串行还原为 ``evaluate_episodes`` 可接受的类型化记录。"""
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if "return" not in row or "success" not in row:
            raise ValueError(f"第 {idx} 行缺少 return/success 列")
        record: dict[str, Any] = {
            "return": float(row["return"]),
            "success": _to_bool(row["success"]),
        }
        if row.get("steps") not in (None, ""):
            record["steps"] = float(row["steps"])
        if "crashed" in row:
            record["crashed"] = _to_bool(row["crashed"])
        records.append(record)
    return records


def collect_results(
    results_dir: Path | str,
    *,
    x: str = DEFAULT_X,
    metric: str = DEFAULT_METRIC,
    smooth: int = 1,
    threshold: Optional[float] = None,
) -> dict[str, Any]:
    """汇总 ``eval.json`` 与 CSV 曲线，生成汇总表与 JSON 报告。

    按 ``AGENTS.md`` §8 / ``Background.md`` §10，图表统一由
    ``scripts/plot_results.py`` 生成；本函数只产出数据与可照敲的绘图命令。
    """
    root = Path(results_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"结果目录不存在: {root}")
    # plot_results.py 的默认出图目录，扫描输入时排除，避免把图当成数据。
    figures = root / "figures"

    display_root = _relative_display(results_dir)
    plot_command = (
        f"python scripts/plot_results.py --results-dir {display_root} "
        f"--x {x} --metric {metric} --smooth {smooth}"
    )
    if threshold is not None:
        plot_command += f" --threshold {threshold:g}"

    report: dict[str, Any] = {
        "results_dir": str(root), "x": x, "metric": metric,
        "smooth": smooth, "threshold": threshold,
        "eval_summaries": [], "curves": [], "episode_summaries": [],
        "plot_command": plot_command, "summary_csv": None, "ok": False,
    }

    # 1) 评测产物：evaluate.py 写出的 eval.json（含多种子聚合结果）
    for path in sorted(root.rglob("eval.json")):
        if figures in path.resolve().parents:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        label = _slug(path.parent.relative_to(root).as_posix())
        report["eval_summaries"].append({
            "variant": label, "path": str(path),
            "aggregate": payload.get("aggregate", {}),
        })

    # 2) 回合明细表：同样来自 evaluate.py 的 summary.csv
    for path in sorted(root.rglob("summary.csv")):
        if figures in path.resolve().parents:
            continue
        rows = plotting.load_csv(path)
        if not rows or "return" not in rows[0] or "success" not in rows[0]:
            continue
        label = _slug(path.parent.relative_to(root).as_posix())
        summary = evaluate_episodes(_episode_records(rows))
        report["episode_summaries"].append({"variant": label, "summary": summary})

    # 3) 学习曲线：含 x/metric 列的 CSV（训练日志或汇总曲线）。
    # 「首次达标回合数」基于原始 CSV 数值计算，平滑只影响绘图命令行。
    for path in sorted(root.rglob("*.csv")):
        if figures in path.resolve().parents:
            continue
        try:
            rows = plotting.load_csv(path)
            xs, ys = plotting.xy(rows, x, metric)
        except (KeyError, ValueError):
            continue
        if not xs:
            continue
        label = _slug(path.parent.relative_to(root).as_posix().replace("/", "_"))
        crossing = (
            plotting.threshold_crossing(xs, ys, threshold)
            if threshold is not None else None
        )
        report["curves"].append({
            "variant": label, "csv": str(path), "points": len(xs),
            "crossing": crossing,
        })

    # 4) 汇总表格：优先用 eval.json 的聚合值，缺失时用回合明细现算
    table: dict[str, dict[str, Any]] = {}
    for item in report["eval_summaries"]:
        agg = item["aggregate"]
        table[item["variant"]] = {
            "source": "eval.json",
            "n_seeds": agg.get("n_seeds", ""),
            "success_rate_mean": agg.get("success_rate_mean", ""),
            "success_rate_std": agg.get("success_rate_std", ""),
            "mean_return_mean": agg.get("mean_return_mean", ""),
            # evaluate.py 已把 crash_rate 纳入 aggregate_seeds 的 keys。
            "crash_rate": agg.get("crash_rate_mean", ""),
        }
    for item in report["episode_summaries"]:
        # eval.json 是多种子正式评测结果，优先级高于单份回合明细；明细只补空缺字段。
        entry = table.get(item["variant"])
        if entry is None:
            entry = {
                "source": "summary.csv", "n_seeds": 1,
                "success_rate_mean": "", "success_rate_std": "",
                "mean_return_mean": "", "crash_rate": "",
            }
            table[item["variant"]] = entry
        summary = item["summary"]
        if entry["success_rate_mean"] == "":
            entry["success_rate_mean"] = summary["success_rate"]
        if entry["mean_return_mean"] == "":
            entry["mean_return_mean"] = summary["mean_return"]
        if entry["crash_rate"] == "" and summary["crash_rate"] is not None:
            entry["crash_rate"] = summary["crash_rate"]
    for item in report["curves"]:
        entry = table.setdefault(item["variant"], {
            "source": "curve", "n_seeds": "",
            "success_rate_mean": "", "success_rate_std": "",
            "mean_return_mean": "", "crash_rate": "",
        })
        entry["crossing"] = "" if item["crossing"] is None else item["crossing"]

    if table:
        summary_path = root / "ablation_summary.csv"
        with summary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
            writer.writeheader()
            for name in sorted(table):
                row = {"variant": name, "crossing": ""}
                row.update(table[name])
                writer.writerow(row)
        report["summary_csv"] = str(summary_path)
        report["table"] = [{"variant": name, **table[name]} for name in sorted(table)]

    report["ok"] = bool(
        report["eval_summaries"] or report["curves"] or report["episode_summaries"]
    )
    # 返回的 report 保留绝对路径便于程序化定位；写入 results/ 的副本全部相对化，
    # 避免把本机路径提交进仓库（AGENTS.md §5）。
    on_disk = copy.deepcopy(report)
    on_disk["results_dir"] = display_root
    if on_disk["summary_csv"]:
        on_disk["summary_csv"] = _repo_relative(
            on_disk["summary_csv"], root, display_root
        )
    for item in on_disk["eval_summaries"]:
        item["path"] = _repo_relative(item["path"], root, display_root)
    for item in on_disk["curves"]:
        item["csv"] = _repo_relative(item["csv"], root, display_root)
    (root / "ablation.json").write_text(
        json.dumps(on_disk, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="单变量消融实验编排与结果汇总")
    parser.add_argument("--config", default=None, help="基础 YAML 配置（缺省用 DEFAULT_CONFIG）")
    parser.add_argument("--variable", default=None,
                        help=f"消融变量，点分配置路径，如 {DEFAULT_VARIABLE}")
    parser.add_argument("--values", default=DEFAULT_VALUES, help="逗号分隔的候选值")
    parser.add_argument("--seeds", default="0,1,2", help="逗号分隔的种子")
    parser.add_argument("--out", default="results/ablation", help="配置与命令输出目录")
    parser.add_argument("--results-dir", default=None, help="已有结果目录（汇总模式）")
    parser.add_argument("--x", default=DEFAULT_X, help="曲线横坐标列名")
    parser.add_argument("--metric", default=DEFAULT_METRIC, help="曲线纵坐标列名")
    parser.add_argument("--smooth", type=int, default=1, help="滑动平均窗口")
    parser.add_argument("--threshold", type=float, default=None,
                        help="达标参考线，并记录首次达标横坐标")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args(argv)

    if args.variable is None and args.results_dir is None:
        parser.error("需指定 --variable（生成配置）或 --results-dir（汇总结果）")

    report: dict[str, Any] = {}
    try:
        if args.variable is not None:
            base = (config_utils.load_config(args.config) if args.config
                    else copy.deepcopy(config_utils.DEFAULT_CONFIG))
            values = [_parse_value(part) for part in args.values.split(",")]
            variants = build_variants(base, args.variable, values)
            report["plan"] = write_variants(variants, _parse_seeds(args.seeds), args.out)
        if args.results_dir is not None:
            report["results"] = collect_results(
                args.results_dir, x=args.x, metric=args.metric,
                smooth=args.smooth, threshold=args.threshold,
            )
    except (ValueError, FileNotFoundError, KeyError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        if "plan" in report:
            plan = report["plan"]
            print(f"variants: {plan['n_variants']}, seeds: {len(plan['seeds'])}")
            print(f"commands: {plan['files']['commands']}")
        if "results" in report:
            res = report["results"]
            print(f"eval_summaries: {len(res['eval_summaries'])}, curves: {len(res['curves'])}")
            print(f"plot_command: {res['plot_command']}")
            print(f"summary_csv: {res['summary_csv'] or 'none'}")
    if "results" in report:
        ok = report["results"]["ok"]
    else:
        ok = "plan" in report
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
