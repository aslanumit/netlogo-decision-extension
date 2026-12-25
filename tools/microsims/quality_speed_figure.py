"""The figure of quality against time per decision: micro-sims by their number of rollouts, the trained
sheep model, and larger models without training, all on the sheep test states.

Usage: python -m tools.microsims.quality_speed_figure --points FILE

FILE is a JSON list of points: name, group ("micro-sims", "trained" or "untrained"), ms (time per
decision), agreement (percent) and regret. Writes docs/reports/figures/quality-speed.png and .pdf.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.microsims import pipeline

COLORS = {"micro-sims": "#257de0", "trained": "#f47230", "untrained": "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PANELS = (
    ("agreement", "Picks a best move, % of states (higher is better)", (0, 100)),
    ("regret", "Reward lost per decision (lower is better)", (0, 28)),
)
RANDOM = {"agreement": 34.1, "regret": 25.95}
# Where a label goes from its point, in points: (x, y, horizontal alignment)
BESIDE = {
    "agreement": {"micro-sims": (0, 9, "center"), "trained": (0, 10, "center")},
    "regret": {"micro-sims": (0, -17, "center"), "trained": (0, 10, "center")},
}
UNTRAINED = {  # these three lie close together and near the line of random moves
    "agreement": {
        "0.8B, untrained": (0, 9, "center"),
        "Gemini Decision 2": (0, 9, "center"),
        "Gemma 4 12B": (0, 9, "center"),
    },
    "regret": {
        "0.8B, untrained": (0, -18, "center"),
        "Gemini Decision 2": (0, -18, "center"),
        "Gemma 4 12B": (6, -18, "center"),
    },
}


def draw(points):
    plt.rcParams |= {"font.family": "sans-serif", "font.size": 9, "pdf.fonttype": 42}
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for axis, (key, title, limits) in zip(axes, PANELS, strict=True):
        axis.axhline(RANDOM[key], color=MUTED, linewidth=1.2, dashes=(2, 3))
        axis.annotate(
            "random moves", (0.26, RANDOM[key]), xytext=(0, 3), color=MUTED,
            textcoords="offset points", va="bottom",
        )  # fmt: skip
        curve = [p for p in points if p["group"] == "micro-sims"]
        axis.plot(
            [p["ms"] for p in curve], [p[key] for p in curve],
            color=COLORS["micro-sims"], linewidth=2, zorder=2,
        )  # fmt: skip
        for p in points:
            axis.plot(
                p["ms"], p[key], marker="o", markersize=8, color=COLORS[p["group"]],
                markeredgecolor="white", markeredgewidth=1.5, zorder=3, clip_on=False,
            )  # fmt: skip
            place = UNTRAINED[key].get(p["name"]) or BESIDE[key][p["group"]]
            axis.annotate(
                p["name"], (p["ms"], p[key]), xytext=place[:2], ha=place[2],
                textcoords="offset points", color=TEXT, va="bottom",
                fontweight="bold" if p["group"] == "trained" else "normal",
            )  # fmt: skip
        axis.set_xscale("log")
        axis.set_xlim(0.25, 1700)
        axis.set_xticks([1, 10, 100, 1000], ["1 ms", "10 ms", "100 ms", "1 s"])
        axis.minorticks_off()
        axis.set_ylim(*limits)
        axis.set_title(title, loc="left", color=TEXT, fontsize=10, fontweight="bold")
        axis.set_xlabel("Time per decision", color=MUTED)
        axis.tick_params(colors=MUTED, length=0)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#bdbdbd")
    names = {
        "micro-sims": "micro-sims, by rollouts",
        "trained": "trained for this task",
        "untrained": "language models without training",
    }
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=COLORS[g], label=n)
        for g, n in names.items()
    ]  # fmt: skip
    figure.legend(
        handles=handles, loc="outside lower center", ncols=3, frameon=False, labelcolor=TEXT,
    )  # fmt: skip
    return figure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True, type=Path)
    args = ap.parse_args()
    figure = draw(json.loads(args.points.read_text()))
    out = pipeline.ROOT / "docs/reports/figures"
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("png", "pdf"):
        figure.savefig(out / f"quality-speed.{kind}", dpi=200, facecolor="white")
    print(f"wrote {out / 'quality-speed'}.png and .pdf")


if __name__ == "__main__":
    main()
