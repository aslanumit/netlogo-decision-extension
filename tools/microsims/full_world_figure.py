"""The figure of the simulation comparison: micro-sims sheep by their number of rollouts, and the
trained sheep's level across it, for food, sheep and wolves.

Usage: python -m tools.microsims.full_world_figure [--trained full-contest]

Reads the summaries of simulate.py runs under <data_dir>/simulations/ (full-<rollouts> with the arm
"rollouts", full-20 also with "random") and writes docs/reports/figures/<trained>.png and .pdf.
"""

import argparse
import json
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.microsims import pipeline

ROLLOUTS = (5, 10, 20, 50, 200)
PANELS = (
    ("sheep_efficiency", "Food found, against chance", 3.2),
    ("sheep", "Sheep", 480),
    ("wolves", "Wolves", 144),
)
MICRO_SIMS, TRAINED = (
    "#257de0",
    "#f47230",
)  # the first two series colours of the palette
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def spread(runs, key):
    values = [r[key] for r in runs]
    return statistics.fmean(values), statistics.stdev(values)


def draw(micro_sims, trained):
    """micro_sims: rollouts -> summaries per seed (1 for random sheep); trained: summaries per seed."""
    plt.rcParams |= {"font.family": "sans-serif", "font.size": 9, "pdf.fonttype": 42}
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.1), layout="constrained")
    x = sorted(micro_sims)
    for axis, (key, title, top) in zip(axes, PANELS, strict=True):
        points = [spread(micro_sims[k], key) for k in x]
        mean, sd = spread(trained, key)
        axis.axhspan(mean - sd, mean + sd, color=TRAINED, alpha=0.15, linewidth=0)
        axis.axhline(mean, color=TRAINED, linewidth=1.5, dashes=(6, 4))
        axis.errorbar(
            x, [m for m, _ in points], [s for _, s in points], color=MICRO_SIMS,
            linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.2,
            elinewidth=1.2, clip_on=False, zorder=3,
        )  # fmt: skip
        axis.set_xscale("log")
        axis.set_xticks(x, ["random" if k == 1 else str(k) for k in x])
        axis.minorticks_off()
        axis.set_xlim(0.85, 260)
        axis.set_ylim(0, top)
        axis.set_title(title, loc="left", color=TEXT, fontsize=10, fontweight="bold")
        axis.set_xlabel("Rollouts per decision", color=MUTED)
        axis.tick_params(colors=MUTED, length=0)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#bdbdbd")
        number = f"{mean:.2f}" if mean < 10 else f"{mean:.0f}"
        axis.annotate(
            f"trained sheep: {number}", (1, mean + sd), xytext=(0, 4),
            textcoords="offset points", color=TEXT, va="bottom", ha="left",
        )  # fmt: skip
    first = spread(micro_sims[50], PANELS[0][0])[0]
    axes[0].annotate(
        "micro-sims sheep", (50, first), xytext=(-6, 8), textcoords="offset points",
        color=TEXT, va="bottom", ha="right",
    )  # fmt: skip
    return figure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trained", default="full-contest")
    args = ap.parse_args()
    config = pipeline.load_config(
        str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    runs = pipeline.ROOT / config["data_dir"] / "simulations"
    read = lambda name: json.loads((runs / name / "summary.json").read_text())
    micro_sims = {k: read(f"full-{k}")["rollouts"] for k in ROLLOUTS}
    micro_sims[1] = read("full-20")["random"]
    figure = draw(micro_sims, read(args.trained)["model"])
    out = pipeline.ROOT / "docs/reports/figures"
    out.mkdir(parents=True, exist_ok=True)
    for kind in ("png", "pdf"):
        figure.savefig(out / f"{args.trained}.{kind}", dpi=200, facecolor="white")
    print(f"wrote {out / args.trained}.png and .pdf")


if __name__ == "__main__":
    main()
