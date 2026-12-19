"""Generate learning-curve figures from results/*/summary.csv files."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _read_summary(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def plot_result_dir(result_dir: str | Path, out_name: str = "curve.png") -> Path:
    result_dir = Path(result_dir)
    summary_path = result_dir / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.csv not found in {result_dir}")
    rows = _read_summary(summary_path)
    if not rows:
        raise ValueError(f"summary.csv is empty: {summary_path}")
    fieldnames = set(rows[0].keys())
    x_key = "episode" if "episode" in fieldnames else ("step" if "step" in fieldnames else None)
    y_key = None
    for candidate in ("eval_success_rate", "success_rate", "return"):
        if candidate in fieldnames:
            y_key = candidate
            break
    if x_key is None or y_key is None:
        raise ValueError(f"summary.csv lacks plottable columns: {sorted(fieldnames)}")
    has_mode = "mode" in fieldnames
    groups: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        try:
            x = float(row[x_key])
            y = float(row[y_key])
        except (TypeError, ValueError):
            continue
        mode = row.get("mode", "run") if has_mode else "run"
        seed = row.get("seed", "0")
        groups[(mode, seed)].append((x, y))

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    for (mode, seed), points in sorted(groups.items()):
        points.sort(key=lambda p: p[0])
        label = f"{mode} seed {seed}" if has_mode else f"seed {seed}"
        ax.plot([p[0] for p in points], [p[1] for p in points], label=label, linewidth=1.4)
    # Mean curve across seeds for each mode.
    if has_mode:
        modes = sorted({k[0] for k in groups})
    else:
        modes = ["run"]
    for mode in modes:
        seed_series = [
            sorted(points, key=lambda p: p[0])
            for (m, _), points in groups.items()
            if m == mode
        ]
        if len(seed_series) <= 1:
            continue
        x_common = [p[0] for p in seed_series[0]]
        y_mean = []
        for idx in range(len(x_common)):
            ys = [s[idx][1] for s in seed_series if idx < len(s)]
            y_mean.append(sum(ys) / len(ys))
        ax.plot(x_common, y_mean, label=f"{mode} mean", linewidth=2.2, linestyle="--")
    ax.set_xlabel(x_key)
    ax.set_ylabel(y_key)
    ax.set_title(f"{result_dir.name}: {y_key} vs {x_key}")
    ax.grid(True, alpha=0.3)
    if groups:
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = result_dir / out_name
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", nargs="+", required=True)
    parser.add_argument("--out-name", default="curve.png")
    args = parser.parse_args()
    for rd in args.result_dir:
        out = plot_result_dir(rd, args.out_name)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
