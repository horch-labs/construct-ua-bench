"""Horizontal bar plot of contract count per domain from bench/domains.csv, for the paper.

Usage:
    python -m src.plot_domain_csv [--csv bench/domains.csv] [--out paper/imgs/domains.pdf]
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from .constants import BENCH_DIR, ROOT

BAR_COLOR = "#3b6ea5"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=BENCH_DIR / "domains.csv")
    p.add_argument("--out", type=Path, default=ROOT / "paper" / "imgs" / "domains.pdf")
    args = p.parse_args()

    with args.csv.open(newline="") as f:
        counts = Counter(row["domain"] for row in csv.DictReader(f))

    # descending by count (ties alphabetical), reversed so the largest bar is on top
    domains, values = zip(*reversed(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))))

    fig, ax = plt.subplots(figsize=(7, 0.19 * len(domains) + 0.5))
    bars = ax.barh(domains, values, color=BAR_COLOR, height=0.75)
    ax.bar_label(bars, padding=3, fontsize=8)

    ax.set_xlabel("Number of contracts")
    ax.tick_params(axis="y", length=0, labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlim(0, max(values) * 1.1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.xaxis.grid(True, color="#e0e0e0", linewidth=0.6)
    ax.set_axisbelow(True)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"{sum(values)} contracts, {len(domains)} domains -> {args.out}")


if __name__ == "__main__":
    main()
