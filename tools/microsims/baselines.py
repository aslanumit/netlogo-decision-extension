"""Rules without a model, for scale next to a model's agreement and regret (sheep only).

The two sheep rules read only the text view in the prompt, so they use no more than the model is
given. Each moves the listed wolves one patch straight ahead and takes, for every move, the
distance from its end to the nearest wolf and whether it ends on grass. They differ in which fact
comes first. Nothing is fitted, and the teacher's values are used only for scoring.

Usage: python -m tools.microsims.baselines [--set val]

evaluate_mlx prints the same rows under a sheep model's results, for the same examples.
"""

import argparse
import math

from tools.microsims import labels, offline_metrics, pipeline, textview, training_files

# Where each move ends in the animal's own frame, as (patches ahead, patches to the right).
MOVES = [
    (math.cos(math.radians(turn)), math.sin(math.radians(turn)))
    for turn in textview.TURNS.values()
]


def has_text_view(record):
    return f"\n{textview.LANDINGS}\n" in record["text"]


def read_sheep_view(text):
    """From a sheep's prompt: whether each move ends on grass, and the listed wolves as (patches
    ahead, patches to the right, facing)."""
    lines = text.split(f"\n{textview.LANDINGS}\n", 1)[1].splitlines()
    grass = []
    for name, line in zip(labels.LABELS, lines[:3], strict=True):
        if not line.startswith(f"{name}: "):
            raise ValueError(f"not a landing line for {name!r}: {line!r}")
        grass.append(line.startswith(f"{name}: grass"))
    title, _, listed = lines[3].partition(": ")
    if title != "Wolves (ahead, right, facing)":
        raise ValueError(f"the wolves should follow the landings, not {lines[3]!r}")
    wolves = []
    for entry in [] if listed == "none" else listed.split("; "):
        ahead, right, facing = (float(v) for v in entry.split(", "))
        wolves.append((ahead, right, facing))
    return grass, wolves


def sheep_scores(text, grass_first):
    """One sortable score per move; the rule takes the highest."""
    grass, wolves = read_sheep_view(text)
    moved = [
        (ahead + math.cos(math.radians(facing)), right + math.sin(math.radians(facing)))
        for ahead, right, facing in wolves
    ]
    scores = []
    for on_grass, move in zip(grass, MOVES, strict=True):
        distance = min((math.dist(move, w) for w in moved), default=math.inf)
        scores.append((on_grass, distance) if grass_first else (distance, on_grass))
    return scores


def uniform_over_best(scores):
    """Probabilities that spread evenly over the moves with the highest score."""
    top = max(scores)
    ties = sum(s == top for s in scores)
    return [(s == top) / ties for s in scores]


RULES = {
    "random": lambda text: [1 / 3] * 3,
    "always left": lambda text: [1.0, 0.0, 0.0],
    "grass, then far from wolves": lambda text: uniform_over_best(
        sheep_scores(text, grass_first=True)
    ),
    "far from wolves, then grass": lambda text: uniform_over_best(
        sheep_scores(text, grass_first=False)
    ),
}


def summaries(records):
    """(rule, summary) for every rule. The losses in the summaries mean nothing for rules."""
    return [
        (name, offline_metrics.summarize(records, [rule(r["text"]) for r in records]))
        for name, rule in RULES.items()
    ]


def markdown(rows):
    """A table of agreement, regret and picks; rows is a list of (name, summary)."""
    lines = [
        "| Policy | Agreement (not three-way ties) | Agreement, a death possible | Regret | Regret, a death possible | Picks left / straight / right |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in rows:
        picks = " / ".join(f"{100 * s['picks'][k]:.0f}%" for k in labels.LABELS)
        lines.append(
            f"| {name} | {100 * s['agreement']:.1f}% of {s['decided']} |"
            f" {100 * s['agreement_danger']:.1f}% of {s['danger']} |"
            f" {s['regret']:.2f} | {s['regret_danger']:.2f} | {picks} |"
        )
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--set", default="val", dest="set_name")
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    records = training_files.read_records(
        pipeline.ROOT / config["data_dir"] / "datasets/sheep" / f"{args.set_name}.jsonl"
    )
    if not all(map(has_text_view, records)):
        raise SystemExit("the rules need data sets built with the text view")
    print("\n".join(markdown(summaries(records))))


if __name__ == "__main__":
    main()
