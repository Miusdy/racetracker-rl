#!/usr/bin/env python3
"""只读环境自检：探测 Python 版本与核心/可选依赖，不安装、不修改任何环境。

用法::

    python scripts/check_env.py            # 文本表格 + 汇总
    python scripts/check_env.py --json     # 机器可读 JSON（脚本/CI 消费）
    python scripts/check_env.py --no-import  # 只查版本，不逐包 import（更快）
    python scripts/check_env.py --strict   # 把 warn 也视为失败（退出码 1）

退出码：0 表示核心依赖满足（且非 strict 模式下的 warn 除外）；1 表示存在缺失、
import 失败或版本不满足要求的必需项。核心依赖清单与 ``requirements.txt`` 对齐。
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import platform
import re
import sys
from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence, TextIO

REQUIRED_PYTHON = "3.11"
SUPPORTED_PYTHON = ("3.10", "3.11", "3.12")
FAILURE_STATUSES = frozenset({"error", "missing"})


@dataclass(frozen=True)
class PackageSpec:
    """一个待探测依赖：发行名、import 模块名与版本下界。"""

    distribution: str
    module: str
    requirement: str = ""
    note: str = ""


@dataclass
class CheckResult:
    name: str
    category: str  # python / core / optional / conditional / info
    status: str  # ok / warn / error / missing / info
    version: Optional[str]
    detail: str
    requirement: str = ""


# 核心直接依赖 8 项（Background.md §7.1）
CORE_PACKAGES: tuple[PackageSpec, ...] = (
    PackageSpec("numpy", "numpy", ">=1.26"),
    PackageSpec("gymnasium", "gymnasium", ">=0.29.1"),
    PackageSpec("torch", "torch", ">=2.2"),
    PackageSpec("pygame", "pygame", ">=2.5"),
    PackageSpec("matplotlib", "matplotlib", ">=3.8"),
    PackageSpec("PyYAML", "yaml", ">=6.0"),
    PackageSpec("tqdm", "tqdm", ">=4.66"),
    PackageSpec("pytest", "pytest", ">=8.0"),
)

# 可选依赖（默认不装，按需引入）
OPTIONAL_PACKAGES: tuple[PackageSpec, ...] = (
    PackageSpec("stable-baselines3", "stable_baselines3", note="参考基线，可选"),
    PackageSpec("pandas", "pandas", note="表格分析，可选"),
    PackageSpec("tensorboard", "tensorboard", note="可视化日志，可选"),
    PackageSpec("Pillow", "PIL", ">=10", note="图像 resize，可选"),
    PackageSpec("imageio", "imageio", note="录制视频，可选"),
    PackageSpec("scipy", "scipy", note="样条/统计，可选"),
)

# 条件依赖（仅方案 B CarRacing；核心达标后再装）
CONDITIONAL_PACKAGES: tuple[PackageSpec, ...] = (
    PackageSpec("box2d-py", "Box2D", note="方案 B CarRacing，条件依赖"),
)


_CLAUSE_RE = re.compile(r"^\s*(>=|<=|==|!=|>|<)\s*([0-9][0-9A-Za-z.\-+]*)\s*$")
_VERSION_RE = re.compile(r"^\s*v?(\d+(?:\.\d+)*)")


def _version_tuple(text: str) -> Optional[tuple[int, ...]]:
    match = _VERSION_RE.match(str(text))
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _compare_versions(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    width = max(len(a), len(b))
    a = a + (0,) * (width - len(a))
    b = b + (0,) * (width - len(b))
    return (a > b) - (a < b)


def satisfies(version: str, requirement: str) -> Optional[bool]:
    """检查版本是否满足 ``>=x.y,<z`` 形式的约束；无法解析时返回 ``None``。"""
    if not requirement or not requirement.strip():
        return True
    ver = _version_tuple(version)
    if ver is None:
        return None
    for clause in requirement.split(","):
        match = _CLAUSE_RE.match(clause)
        if not match:
            return None
        op, target_text = match.groups()
        target = _version_tuple(target_text)
        if target is None:
            return None
        cmp = _compare_versions(ver, target)
        if op == ">=":
            ok = cmp >= 0
        elif op == ">":
            ok = cmp > 0
        elif op == "<=":
            ok = cmp <= 0
        elif op == "<":
            ok = cmp < 0
        elif op == "==":
            ok = cmp == 0
        else:  # "!="
            ok = cmp != 0
        if not ok:
            return False
    return True


def check_python(version_info: Optional[Sequence[int]] = None) -> CheckResult:
    """检查 Python 版本：3.11 推荐，3.10–3.12 可接受，其余报错。"""
    if version_info is None:
        version_info = sys.version_info
    parts = tuple(int(part) for part in version_info[:3])
    version = ".".join(str(part) for part in parts)
    major_minor = ".".join(str(part) for part in parts[:2])
    if major_minor == REQUIRED_PYTHON:
        return CheckResult("python", "python", "ok", version, f"推荐版本 {REQUIRED_PYTHON}")
    if major_minor in SUPPORTED_PYTHON:
        return CheckResult(
            "python",
            "python",
            "warn",
            version,
            f"不在推荐版本 {REQUIRED_PYTHON}（3.10–3.12 可接受）",
        )
    return CheckResult(
        "python",
        "python",
        "error",
        version,
        f"需要 Python {REQUIRED_PYTHON}（3.10–3.12 可接受），当前 {version}",
    )


def _distribution_version(distribution: str) -> Optional[str]:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_exists(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def check_package(
    spec: PackageSpec,
    *,
    category: str = "core",
    import_check: bool = True,
) -> CheckResult:
    """探测单个依赖：是否安装、能否 import、版本是否满足下界。"""
    dist_version = _distribution_version(spec.distribution)
    if dist_version is None and not _module_exists(spec.module):
        if category == "core":
            need = f"{spec.distribution}{spec.requirement}"
            return CheckResult(
                spec.distribution,
                category,
                "missing",
                None,
                f"未安装；需要 {need}",
                spec.requirement,
            )
        label = "条件依赖（方案 B）" if category == "conditional" else "可选"
        return CheckResult(
            spec.distribution,
            category,
            "info",
            None,
            f"未安装（{label}）",
            spec.requirement,
        )

    module = None
    if import_check:
        try:
            module = importlib.import_module(spec.module)
        except Exception as exc:  # noqa: BLE001 - 需要报告任意 import 失败
            return CheckResult(
                spec.distribution,
                category,
                "error",
                dist_version,
                f"import 失败: {type(exc).__name__}: {exc}",
                spec.requirement,
            )

    version = dist_version
    if version is None and module is not None:
        raw = getattr(module, "__version__", None)
        version = None if raw is None else str(raw)
    if version is None:
        return CheckResult(
            spec.distribution,
            category,
            "warn",
            None,
            "已安装但无法获取版本号",
            spec.requirement,
        )

    satisfied = satisfies(version, spec.requirement)
    if satisfied is True:
        detail = f"满足 {spec.requirement}" if spec.requirement else "已安装"
        return CheckResult(
            spec.distribution, category, "ok", version, detail, spec.requirement
        )
    if satisfied is False:
        if category == "core":
            return CheckResult(
                spec.distribution,
                category,
                "error",
                version,
                f"版本不满足要求 {spec.requirement}",
                spec.requirement,
            )
        return CheckResult(
            spec.distribution,
            category,
            "warn",
            version,
            f"版本低于建议 {spec.requirement}",
            spec.requirement,
        )
    return CheckResult(
        spec.distribution,
        category,
        "warn",
        version,
        f"无法解析版本约束 {spec.requirement}",
        spec.requirement,
    )


def check_torch_cuda(*, import_check: bool = True) -> CheckResult:
    """探测 torch 的 CUDA 可用性（仅信息项，不影响退出码）。"""
    if _module_exists("torch") is False and _distribution_version("torch") is None:
        return CheckResult("torch.cuda", "info", "info", None, "未安装 torch，跳过 CUDA 检测")
    if not import_check:
        return CheckResult("torch.cuda", "info", "info", None, "已跳过（--no-import）")
    try:
        torch = importlib.import_module("torch")
    except Exception as exc:  # noqa: BLE001
        return CheckResult(
            "torch.cuda", "info", "error", None, f"torch 导入失败: {type(exc).__name__}: {exc}"
        )
    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - 极端情况下 cuda 探测本身抛错
        cuda_available = False
    if cuda_available:
        try:
            name = str(torch.cuda.get_device_name(0))
        except Exception:  # pragma: no cover
            name = "unknown"
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        return CheckResult(
            "torch.cuda",
            "info",
            "ok",
            None if cuda_version is None else str(cuda_version),
            f"CUDA 可用: {name}",
        )
    return CheckResult("torch.cuda", "info", "info", None, "CPU 模式（方案 A 足够）")


def run_checks(*, import_check: bool = True) -> list[CheckResult]:
    """执行全部探测并返回结果列表。"""
    results: list[CheckResult] = [check_python()]
    for spec in CORE_PACKAGES:
        results.append(check_package(spec, category="core", import_check=import_check))
    results.append(check_torch_cuda(import_check=import_check))
    for spec in OPTIONAL_PACKAGES:
        results.append(check_package(spec, category="optional", import_check=import_check))
    for spec in CONDITIONAL_PACKAGES:
        results.append(
            check_package(spec, category="conditional", import_check=import_check)
        )
    return results


def summarize(results: Sequence[CheckResult]) -> dict[str, Any]:
    """汇总各状态计数与失败标记。"""
    counts = {"ok": 0, "warn": 0, "error": 0, "missing": 0, "info": 0}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    counts["warnings"] = counts["warn"]
    counts["failed"] = any(r.status in FAILURE_STATUSES for r in results)
    return counts


def build_payload(results: Sequence[CheckResult], summary: dict[str, Any], ok: bool) -> dict[str, Any]:
    return {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "checks": [asdict(result) for result in results],
        "summary": summary,
        "ok": bool(ok),
    }


def format_text(results: Sequence[CheckResult], summary: dict[str, Any], ok: bool) -> str:
    lines = [
        f"Python {platform.python_version()} ({platform.python_implementation()}) "
        f"@ {platform.platform()}",
        "",
    ]
    width = max((len(r.name) for r in results), default=0)
    for result in results:
        name = result.name.ljust(width)
        version = f" {result.version}" if result.version else ""
        requirement = f" [{result.requirement}]" if result.requirement else ""
        lines.append(
            f"[{result.status.upper():5s}] {name}{version}{requirement} - {result.detail}"
        )
    lines.append("")
    lines.append(
        "汇总: "
        f"ok={summary['ok']} warn={summary['warn']} error={summary['error']} "
        f"missing={summary['missing']} info={summary['info']}"
    )
    lines.append("结论: 通过" if ok else "结论: 未通过（存在缺失/错误/严格模式下的警告）")
    return "\n".join(lines)


def main(
    argv: Optional[Sequence[str]] = None, stdout: Optional[TextIO] = None
) -> int:
    parser = argparse.ArgumentParser(
        description="racetrack-rl 只读环境自检（不安装、不修改环境）"
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 输出，便于脚本消费")
    parser.add_argument(
        "--no-import",
        action="store_true",
        help="只查发行元数据与版本，不逐包 import（更快）",
    )
    parser.add_argument("--strict", action="store_true", help="把 warn 也视为失败")
    args = parser.parse_args(argv)

    out = stdout if stdout is not None else sys.stdout
    results = run_checks(import_check=not args.no_import)
    summary = summarize(results)
    ok = not summary["failed"] and not (args.strict and summary["warnings"] > 0)
    if args.json:
        out.write(json.dumps(build_payload(results, summary, ok), ensure_ascii=False, indent=2))
        out.write("\n")
    else:
        out.write(format_text(results, summary, ok))
        out.write("\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
