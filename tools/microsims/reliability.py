"""How many rollouts per action does the teacher need? (plan Task 4 Step 3)

For each example of a set collected with many rollouts, two disjoint groups of K rollouts per
action each name a best action. The report gives how often the two agree, over all examples and
over the clear ones (best action ahead of the second by more than 3 standard errors on all
rollouts), the mean regret (what the choice of the first K rollouts costs in reward, judged by the
last K rollouts), and the make-up of the examples.

Usage: python -m tools.microsims.reliability --set sample [--k 10 30 100]
"""

import argparse
import statistics

from tools.microsims import labels, pipeline


def gap(q):
    """The best value minus the second best."""
    ordered = sorted(q)
    return ordered[-1] - ordered[-2]


def rewards_of(row):
    return [row[c] for c in pipeline.REWARD_COLUMNS]


def summarize(rows, ks, config):
    """The reliability table and the make-up of one species' examples, as Markdown lines."""
    examples = [rewards_of(r) for r in rows]
    n = len(examples)
    lines = [
        "| K per action | Same best action, all | Same best action, clear | Clear examples | Mean regret |",
        "|---|---|---|---|---|",
    ]
    for k in ks:
        every, clear, n_clear = labels.split_half_agreement(examples, k)
        regret = labels.mean_regret(examples, k, k)
        lines.append(
            f"| {k} | {every:.3f} | {clear:.3f} | {n_clear} of {n} | {regret:.2f} |"
        )
    q = [labels.q_values(e) for e in examples]
    gaps = sorted(gap(v) for v in q)
    penalty, teacher = config["world"]["death_penalty"], config["teacher"]
    with_death = sum(
        any(
            labels.died(x, penalty, teacher["length"], teacher["discount"])
            for r in e
            for x in r
        )
        for e in examples
    )
    tied = [v for v in q if gap(v) < 1e-9]
    untied = [labels.LABELS[labels.best(v)] for v in q if gap(v) >= 1e-9]
    shares = ", ".join(f"{name} {untied.count(name) / n:.0%}" for name in labels.LABELS)
    lines += [
        "",
        f"- Examples: {n}; with a death in at least one rollout: {with_death} ({with_death / n:.0%}).",
        (
            f"- Gap between the best and the second action (all rollouts): median {statistics.median(gaps):.2f},"
            f" 10th percentile {gaps[n // 10]:.2f}, 90th percentile {gaps[9 * n // 10]:.2f}."
        ),
        f"- Best action (all rollouts): {shares}; exact ties for the best {len(tied) / n:.0%}.",
    ]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--set", required=True, dest="set_name")
    ap.add_argument("--k", type=int, nargs="+", default=[10, 30, 100])
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    for species in pipeline.SPECIES:
        rows = pipeline.read_rows(
            pipeline.ROOT / config["data_dir"] / "sets" / args.set_name / species
        )
        print(f"### {species}\n")
        print("\n".join(summarize(rows, args.k, config)))
        print()


if __name__ == "__main__":
    main()
