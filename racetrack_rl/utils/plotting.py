"""Headless plotting utilities (matplotlib Agg backend)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save_curve(
    series: dict[str, tuple[Iterable[float], Iterable[float]]],
    path: str | Path,
    title: str = "",
    xlabel: str = "step",
    ylabel: str = "value",
    ylim: tuple[float, float] | None = None,
) -> Path:
    """Plot one or more (x, y) series to a PNG file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    for label, (xs, ys) in series.items():
        ax.plot(list(xs), list(ys), label=label, linewidth=1.6)
    if title:
        ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    if series:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
