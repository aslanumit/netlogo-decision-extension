"""Summarize the micro-simulation reference runs (plan Task 2 Steps 5 and 6).

Reads the BehaviorSpace tables written from experiments/micro-sims/reference.xml and reports, per
setting (number of rollouts x rollout length), the measures of Head & Wilensky (2018):
efficiency over the whole run and the mean sheep population from tick 500. Intervals are 95%
t-intervals over the repetitions.

Usage (conda env decision-tools):
  python -m tools.microsims.reference_report --sheep <reference-sheep.csv> \
      --wolves <reference-wolves.csv> --out <folder>
"""

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats

TABLE_HEADER_LINES = 6
POPULATION_FROM_TICK = 500
SEED_COLUMN = "(behaviorspace-run-number - 1) mod 20"

# Values read from the paper's text and figures (vision 5, 2,000 ticks, 20 repetitions).
PAPER = {
    ("sheep", "efficiency"): {"random": 0.93, "20 rollouts": 2.8},
    ("sheep", "sheep_population"): {"random": 161, "20 rollouts": 315},
    ("wolf", "efficiency"): {"random": 0.79, "20 rollouts": 0.98},
    ("wolf", "sheep_population"): {"random": 162, "20 rollouts": 134},
}

# Categorical slots 1 to 3 of the chart palette, one per rollout length.
LENGTH_COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def read_table(path):
    """A BehaviorSpace table as a data frame, without its six preamble lines."""
    return pd.read_csv(path, skiprows=TABLE_HEADER_LINES)


def per_run(table, species):
    """One row per finished run: settings, seed, efficiencies and mean sheep population.

    species is "sheep" or "wolf": the species that used rollouts in this experiment.
    """
    last_step = table["[step]"].max()
    rows = []
    for run, g in table.groupby("[run number]"):
        end = g[g["[step]"] == last_step]
        if end.empty:
            continue  # unfinished run
        end = end.iloc[0]
        sheep_actions = end["total-sheep-actions"]
        wolf_actions = end["total-wolf-actions"]
        late = g[g["[step]"] >= POPULATION_FROM_TICK]
        rows.append(
            {
                "run": run,
                "seed": end[SEED_COLUMN],
                "rollouts": end[f"{species}-sim-num"],
                "length": end[f"{species}-sim-length"],
                "sheep_efficiency": end["sheep-efficiency-weighted-sum"] / sheep_actions
                if sheep_actions
                else 0.0,
                "wolf_efficiency": end["wolf-efficiency-weighted-sum"] / wolf_actions
                if wolf_actions
                else 0.0,
                "escape_efficiency": end["sheep-escape-efficiency-weighted-sum"]
                / wolf_actions
                if wolf_actions
                else 0.0,
                "sheep_population": late["count sheep"].mean(),
                "wolf_population": late["count wolves"].mean(),
            }
        )
    return pd.DataFrame(rows)


def interval(values, level=0.95):
    """Mean and half-width of the t-interval of a sample."""
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, float("nan")
    half = float(stats.t.ppf(0.5 + level / 2, n - 1) * values.std(ddof=1) / n**0.5)
    return mean, half


def per_setting(runs, measures):
    """Mean and 95% half-width of each measure per (rollouts, length)."""
    rows = []
    for (rollouts, length), g in runs.groupby(["rollouts", "length"]):
        row = {"rollouts": int(rollouts), "length": int(length), "n": len(g)}
        for m in measures:
            row[m], row[m + "_ci"] = interval(g[m])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["length", "rollouts"]).reset_index(drop=True)


def markdown_table(summary, measures, digits):
    """The per-setting summary as a Markdown table."""
    head = ["rollouts", "length", "n"] + measures
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in summary.iterrows():
        cells = [str(int(r["rollouts"])), str(int(r["length"])), str(int(r["n"]))]
        cells += [
            f"{r[m]:.{digits[m]}f} ± {r[m + '_ci']:.{digits[m]}f}" for m in measures
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_panel(ax, summary, measure, title, ylabel, paper):
    """One measure against the number of rollouts, one line per rollout length."""
    for length, g in summary.groupby("length"):
        color = LENGTH_COLORS[int(length)]
        ax.fill_between(
            g["rollouts"],
            g[measure] - g[measure + "_ci"],
            g[measure] + g[measure + "_ci"],
            color=color,
            alpha=0.18,
            linewidth=0,
        )
        ax.plot(
            g["rollouts"],
            g[measure],
            color=color,
            linewidth=2,
            solid_capstyle="round",
            marker="o",
            markersize=4,
            label=f"length {int(length)}",
        )
    for name, value in paper.items():
        ax.axhline(value, color=INK_SECONDARY, linewidth=1.5, dashes=(6, 4), zorder=1)
        ax.annotate(
            f"paper, {name}: {value}",
            xy=(1, value),
            xycoords=("axes fraction", "data"),
            xytext=(-4, 3),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8,
            color=INK_SECONDARY,
        )
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("number of rollouts", color=INK_SECONDARY, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=9)
    ax.set_xticks(sorted(summary["rollouts"].unique()))
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheep")
    ap.add_argument("--wolves")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    experiments = [
        (s, p) for s, p in (("sheep", args.sheep), ("wolf", args.wolves)) if p
    ]
    fig, axes = plt.subplots(
        len(experiments), 2, figsize=(11, 4.2 * len(experiments)), squeeze=False
    )
    report = []
    for i, (species, path) in enumerate(experiments):
        runs = per_run(read_table(path), species)
        runs.to_csv(out / f"reference-{species}-runs.csv", index=False)
        measures = [
            f"{species}_efficiency",
            "escape_efficiency",
            "sheep_population",
            "wolf_population",
        ]
        summary = per_setting(runs, measures)
        summary.to_csv(out / f"reference-{species}-summary.csv", index=False)
        digits = dict.fromkeys(measures, 3) | {
            "sheep_population": 1,
            "wolf_population": 1,
        }
        other = "wolves" if species == "sheep" else "sheep"
        who = "Sheep" if species == "sheep" else "Wolves"
        report.append(
            f"### {who} use rollouts, {other} are random ({len(runs)} runs)\n"
        )
        report.append(markdown_table(summary, measures, digits) + "\n")
        plot_panel(
            axes[i][0],
            summary,
            f"{species}_efficiency",
            f"{who} use rollouts: {species} efficiency",
            f"{species} efficiency",
            PAPER[(species, "efficiency")],
        )
        plot_panel(
            axes[i][1],
            summary,
            "sheep_population",
            f"{who} use rollouts: sheep population",
            f"mean number of sheep, ticks {POPULATION_FROM_TICK}+",
            PAPER[(species, "sheep_population")],
        )
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="rollout length",
        frameon=False,
        fontsize=8,
        title_fontsize=8,
        loc="lower center",
        ncol=len(labels),
    )
    fig.tight_layout(rect=(0, 0.06 / len(experiments), 1, 1))
    fig.savefig(out / "reference.png", dpi=160, facecolor="white")
    (out / "reference.md").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
