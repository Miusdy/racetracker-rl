"""Run the E4 curriculum vs direct-training experiment across multiple seeds."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import mean_std, write_json  # noqa: E402
from plot_results import plot_result_dir  # noqa: E402
from racetrack_rl.utils.config import load_config, save_config  # noqa: E402


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curriculum-config", default="configs/curriculum.yaml")
    parser.add_argument("--direct-config", default="configs/dqn_hard.yaml")
    parser.add_argument("--output-dir", default="results/curriculum")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--checkpoint-dir", default="checkpoints/curriculum")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    modes = [
        ("curriculum", Path(args.curriculum_config)),
        ("direct", Path(args.direct_config)),
    ]
    all_metrics: dict[str, list[dict[str, Any]]] = {m: [] for m, _ in modes}
    parent_rows: list[dict[str, str]] = []

    for mode, config_path in modes:
        mode_dir = output_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)
        mode_rows: list[dict[str, str]] = []
        for seed in args.seeds:
            leaf = mode_dir / f"seed_{seed}"
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / "train.py"),
                "--config",
                str(config_path),
                "--seed",
                str(seed),
                "--output-dir",
                str(leaf),
                "--checkpoint-dir",
                str(Path(args.checkpoint_dir) / mode),
            ]
            print("running:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
            with (leaf / "eval.json").open("r", encoding="utf-8") as fh:
                metrics = json.load(fh)
            all_metrics[mode].append(metrics)
            mode_rows.extend(_read_csv(leaf / "summary.csv"))
        # Mode-level aggregate artifacts.
        save_config(load_config(config_path), mode_dir / "config.yaml")
        summary_fields = [
            "mode",
            "seed",
            "episode",
            "step",
            "eval_success_rate",
            "mean_return",
            "wall_rate",
            "timeout_rate",
            "track_id",
        ]
        with (mode_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=summary_fields)
            writer.writeheader()
            for row in mode_rows:
                writer.writerow({k: row.get(k, "") for k in summary_fields})
        successes = [float(m["success_rate"]) for m in all_metrics[mode]]
        eval_payload = {
            "experiment": "E4_curriculum",
            "mode": mode,
            "seeds": args.seeds,
            "per_seed": all_metrics[mode],
            "aggregate": {
                "success_rate_mean": mean_std(successes)[0],
                "success_rate_std": mean_std(successes)[1],
                "mean_return_mean": mean_std([float(m["mean_return"]) for m in all_metrics[mode]])[0],
            },
        }
        write_json(eval_payload, mode_dir / "eval.json")
        plot_result_dir(mode_dir)
        parent_rows.extend(mode_rows)

    # Parent-level artifacts.
    save_config(load_config(args.curriculum_config), output_dir / "config.yaml")
    save_config(load_config(args.direct_config), output_dir / "direct_config.yaml")
    summary_fields = [
        "mode",
        "seed",
        "episode",
        "step",
        "eval_success_rate",
        "mean_return",
        "wall_rate",
        "timeout_rate",
        "track_id",
    ]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields)
        writer.writeheader()
        for row in parent_rows:
            writer.writerow({k: row.get(k, "") for k in summary_fields})
    parent_eval = {
        "experiment": "E4_curriculum",
        "seeds": args.seeds,
        "modes": {
            mode: {
                "success_rate_mean": mean_std(
                    [float(m["success_rate"]) for m in all_metrics[mode]]
                )[0],
                "success_rate_std": mean_std(
                    [float(m["success_rate"]) for m in all_metrics[mode]]
                )[1],
                "steps_to_80": [m.get("steps_to_80") for m in all_metrics[mode]],
                "stage_durations": [m.get("stage_durations", []) for m in all_metrics[mode]],
            }
            for mode, _ in modes
        },
        "per_seed": all_metrics,
    }
    write_json(parent_eval, output_dir / "eval.json")
    plot_result_dir(output_dir)
    for mode in all_metrics:
        print(
            f"[E4] {mode}: success mean={parent_eval['modes'][mode]['success_rate_mean']:.3f} "
            f"std={parent_eval['modes'][mode]['success_rate_std']:.3f}"
        )


if __name__ == "__main__":
    main()
