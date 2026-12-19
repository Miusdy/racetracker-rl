"""Print tabular state-space size statistics for the E1 discussion."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from racetrack_rl.agents.tabular_q import StateDiscretizer, estimate_state_space_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rays", nargs="+", type=int, default=[3, 7])
    parser.add_argument("--bins", nargs="+", type=int, default=[4, 5])
    args = parser.parse_args()
    report = {}
    for rays in args.rays:
        for bins in args.bins:
            n_states = estimate_state_space_size(
                n_rays=rays,
                ray_bins=bins,
                speed_bins=4,
                heading_bins=5,
                distance_bins=5,
            )
            report[f"{rays}rays_x{bins}bins"] = {
                "n_rays": rays,
                "ray_bins": bins,
                "speed_bins": 4,
                "heading_bins": 5,
                "distance_bins": 5,
                "n_states": n_states,
            }
    disc = StateDiscretizer()
    report["default_tabular_config"] = {
        "n_states": disc.n_states,
        "config": disc.to_dict(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
