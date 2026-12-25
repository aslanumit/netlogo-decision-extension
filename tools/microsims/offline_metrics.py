"""Offline measures of a model's label probabilities against the teacher (plan Task 6 Step 6).

Pure functions on data set records (dataset.py) and one probability triple per record, in the
order left, straight, right.
"""

import itertools
import math
import statistics

from tools.microsims import labels


def cross_entropy(target, p):
    """H(target, p) in nats; a probability of zero counts as 1e-12."""
    return -sum(
        t * math.log(max(x, 1e-12)) for t, x in zip(target, p, strict=True) if t > 0
    )


def choices(p):
    """Indices of the most probable labels: more than one on an exact tie.

    The extension breaks exact ties at random, so the measures below average over them.
    """
    top = max(p)
    return [i for i, x in enumerate(p) if x == top]


def regret(q, picks):
    """The teacher's value of its best action minus that of the choice, averaged over ties."""
    return max(q) - statistics.fmean(q[i] for i in picks)


def agreement(best, picks):
    """The share of the tied choices that are among the teacher's best actions."""
    return statistics.fmean(labels.LABELS[i] in best for i in picks)


def summarize(records, probabilities):
    """The offline measures for one model on one set.

    Losses are in nats per example, on the label alone. "agreement" is the share of examples in
    which the model's most probable label is one of the teacher's best actions; exact three-way
    ties are left out of it, since every label agrees there.
    """
    if len(records) != len(probabilities) or not records:
        raise ValueError("need one probability triple per record")
    n = len(records)
    picks = [choices(p) for p in probabilities]
    decided = [i for i, r in enumerate(records) if len(r["best"]) < 3]
    clear = [i for i, r in enumerate(records) if r["clear"]]
    danger = [i for i, r in enumerate(records) if r["death"]]
    agree = lambda idx: (
        statistics.fmean(agreement(records[i]["best"], picks[i]) for i in idx)
        if idx
        else float("nan")
    )
    mean_regret = lambda idx: (
        statistics.fmean(regret(records[i]["q"], picks[i]) for i in idx)
        if idx
        else float("nan")
    )
    everything = list(range(n))
    return {
        "examples": n,
        "loss_targets": statistics.fmean(
            cross_entropy(r["target"], p)
            for r, p in zip(records, probabilities, strict=True)
        ),
        "loss_labels": statistics.fmean(
            -math.log(max(p[labels.LABELS.index(r["label"])], 1e-12))
            for r, p in zip(records, probabilities, strict=True)
        ),
        "loss_floor": statistics.fmean(
            cross_entropy(r["target"], r["target"]) for r in records
        ),
        "loss_uniform": math.log(3),
        "agreement": agree(decided),
        "agreement_clear": agree(clear),
        "agreement_danger": agree(danger),
        "decided": len(decided),
        "clear": len(clear),
        "danger": len(danger),
        "regret": mean_regret(everything),
        "regret_danger": mean_regret(danger),
        "regret_random": statistics.fmean(
            max(r["q"]) - statistics.fmean(r["q"]) for r in records
        ),
        "regret_worst": statistics.fmean(max(r["q"]) - min(r["q"]) for r in records),
        "picks": {
            name: math.fsum(1 / len(c) for c in picks if i in c) / n
            for i, name in enumerate(labels.LABELS)
        },
        "mean_top_probability": statistics.fmean(max(p) for p in probabilities),
    }


def calibration(records, probabilities, bins=10):
    """Do the probabilities mean what they say? Of the choices given 70%, 70% should be right.

    A choice is right if it is one of the teacher's best actions; states where all three are best are left
    out. "bins" are groups of equal size by the probability of the choice: (mean probability, share right,
    states). "error" is the mean gap between the two (the expected calibration error).
    """
    rows = sorted(
        (max(p), agreement(r["best"], choices(p)))
        for r, p in zip(records, probabilities, strict=True)
        if len(r["best"]) < 3
    )
    edges = [round(i * len(rows) / bins) for i in range(bins + 1)]
    groups = [rows[a:b] for a, b in itertools.pairwise(edges) if b > a]
    table = [
        (statistics.fmean(p for p, _ in g), statistics.fmean(x for _, x in g), len(g))
        for g in groups
    ]
    return {
        "mean_probability": statistics.fmean(p for p, _ in rows),
        "share_right": statistics.fmean(x for _, x in rows),
        "error": sum(abs(p - x) * n for p, x, n in table) / len(rows),
        "bins": table,
    }


def markdown(rows):
    """A table of summaries; rows is a list of (name, summary)."""
    lines = [
        "| Model | Loss on targets | Loss on labels | Floor / uniform | Agreement (not three-way ties) | Agreement, clear | Agreement, a death possible | Regret | Regret, a death possible | Regret of a random / the worst choice | Picks left / straight / right |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in rows:
        picks = " / ".join(f"{100 * s['picks'][k]:.0f}%" for k in labels.LABELS)
        lines.append(
            f"| {name} | {s['loss_targets']:.3f} | {s['loss_labels']:.3f} | {s['loss_floor']:.3f} / {s['loss_uniform']:.3f} |"
            f" {100 * s['agreement']:.1f}% of {s['decided']} | {100 * s['agreement_clear']:.1f}% of {s['clear']} |"
            f" {100 * s['agreement_danger']:.1f}% of {s['danger']} | {s['regret']:.2f} | {s['regret_danger']:.2f} |"
            f" {s['regret_random']:.2f} / {s['regret_worst']:.2f} | {picks} |"
        )
    return lines
