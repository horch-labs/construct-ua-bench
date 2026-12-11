"""Cost vs macro F1 scatter with the Pareto frontier, one point per model, for the paper.

Scores come from bench.summarize, i.e. computed exactly as bench.py reports them.
Models that failed some contracts are drawn hollow: their F1 covers only the contracts
they processed and their cost excludes the rejected ones.

Usage:
    python -m src.plot_pareto [--db results/bench.sqlite] [--schema full] [--out paper/imgs/pareto.pdf]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from .bench import SCHEMAS, load_schema, open_db, summarize
from .constants import BENCH_DB_PATH, ROOT

# fixed categorical order, assigned by model (sorted by provider) so a color always means the same model
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FRONTIER_COLOR = "#9a9a9a"
LABEL_NUDGE = {  # model -> (offset in points, horizontal alignment)
    "deepseek-flash": ((-7, -3), "right"),
    "glm-5.3-flash": ((0, 7), "center"),
    "mistral-small-latest": ((6, -10), "left"),
}


def pareto_frontier(points: list[dict]) -> list[dict]:
    """Points no other point beats on both axes (cheaper or equal cost AND higher or equal F1)."""
    frontier, best = [], -1.0
    for p in sorted(points, key=lambda p: (p["cost"], -p["f1"])):
        if p["f1"] > best:
            frontier.append(p)
            best = p["f1"]
    return frontier


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=BENCH_DB_PATH)
    ap.add_argument("--schema", default="full", choices=SCHEMAS)
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "imgs" / "pareto.pdf")
    args = ap.parse_args()

    db = open_db(args.db)
    schema = load_schema(SCHEMAS[args.schema][0])
    points = []
    rows = db.execute("SELECT DISTINCT provider, model FROM results WHERE schema = ? ORDER BY provider, model",
                      (args.schema,)).fetchall()
    for r in rows:
        run = {"provider": r["provider"], "model": r["model"], "schema": args.schema}
        t = summarize(db, run, schema)
        points.append({"model": r["model"], "cost": t["cost"], "f1": t["macro"][2],
                       "complete": t["failed"] == 0})

    frontier = pareto_frontier(points)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([p["cost"] for p in frontier], [p["f1"] for p in frontier],
            color=FRONTIER_COLOR, linewidth=1.2, linestyle="--", zorder=1, label="Pareto frontier")
    for i, p in enumerate(points):
        color = PALETTE[i % len(PALETTE)]
        ax.scatter(p["cost"], p["f1"], s=50, zorder=2, color=color if p["complete"] else "white",
                   edgecolors=color, linewidths=1.8)
    # marker-style key: hollow = scores cover only the contracts the model processed
    ax.scatter([], [], s=50, color="#555555", label="all 63 contracts processed")
    ax.scatter([], [], s=50, color="white", edgecolors="#555555", linewidths=1.8, label="some contracts failed")
    for p in points:
        # labels go right of the point; nudged where they would sit on the frontier line or each other
        offset, ha = LABEL_NUDGE.get(p["model"], ((6, -3), "left"))
        ax.annotate(p["model"], (p["cost"], p["f1"]), xytext=offset, textcoords="offset points",
                    fontsize=8, ha=ha)

    ax.set_xlabel("Total cost (USD)")
    ax.set_ylabel("Macro F1")
    ax.tick_params(labelsize=8)
    ax.set_xlim(-0.3, max(p["cost"] for p in points) * 1.3)  # room for labels of the rightmost points
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color="#e0e0e0", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("frontier:", ", ".join(p["model"] for p in frontier), "->", args.out)


if __name__ == "__main__":
    main()
