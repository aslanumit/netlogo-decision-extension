"""Build the data sets from the collected examples and report on them (plan Task 5).

For every species and set (train, val, test) this draws `size` examples at random from what was
collected, computes the teacher's values, the target and the label of each, and writes one JSON
line per example to <data_dir>/datasets/<species>/<set>.jsonl. It also writes report.md (numbers
for gate G2) and examples.html (ties and states with a death in a rollout) next to them.

The teacher's values come from the rollouts that NetLogo stored in the rows or, with
teacher.source "offline", from teacher.py, which repeats them with many more rollouts.

Usage: python -m tools.microsims.dataset [--sets train val test] [--species sheep]
           [--proposal FILE]

--proposal builds sets with changed settings for review: the file holds only the keys that differ
from the config, among them `datasets_dir`, the folder under <data_dir> to write to. The data sets
in force (<data_dir>/datasets) are not touched, and neither the training files nor the evaluation
read a proposal's folder.
"""

import argparse
import collections
import json
import math
import random
import shutil
import statistics

from tools.microsims import contest, labels, pipeline, prompts, sample_sheet, teacher

CLEAR_MARGIN = (
    0.05  # the plan's "clear state": top target at least this far above the second
)


def netlogo_values(row, config):
    """The teacher's values from the rollout rewards in the row."""
    settings = config["teacher"]
    rewards = [row[c][: settings["rollouts"]] for c in pipeline.REWARD_COLUMNS]
    if min(len(r) for r in rewards) < settings["rollouts"]:
        raise ValueError(
            f"example {row['id']} has fewer than {settings['rollouts']} rollouts per action"
        )
    penalty = config["world"]["death_penalty"]
    return {
        "q": labels.q_values(rewards),
        "standard_error": labels.standard_errors(rewards),
        "death": any(
            labels.died(x, penalty, settings["length"], settings["discount"])
            for r in rewards
            for x in r
        ),
    }


def teacher_values(rows, config, species):
    """The teacher's values for every row, from the source that the config names for the species."""
    source = pipeline.for_species(config["teacher"].get("source", "netlogo"), species)
    if source == "netlogo":
        return [netlogo_values(r, config) for r in rows]
    if source == "offline":
        solved = teacher.solve_rows(
            rows,
            config,
            config["teacher"]["offline_rollouts"],
            config["labels"]["seed"],
        )
        return [v | {"death": max(v["death_share"]) > 0} for v in solved]
    raise ValueError(f"unknown teacher.source: {source}")


def record(row, config, values=None):
    """One data set entry from a collected row. values: its entry of teacher_values."""
    values = values or netlogo_values(row, config)
    rule, q = config["labels"], values["q"]
    target = labels.softmax(q, rule["tau"])
    ordered = sorted(target)
    return {
        "id": row["id"],
        "species": row["species"],
        "picture": row["picture"],
        "text": prompts.build(row, config),
        "label": labels.choose_label(
            q,
            pipeline.for_species(rule["rule"], row["species"]),
            rule["tau"],
            labels.rng_for(rule["seed"], row["id"]),
        ),
        "target": target,
        "q": q,
        "standard_error": values["standard_error"],
        "best": labels.best_labels(q),
        "clear": ordered[-1] - ordered[-2] >= CLEAR_MARGIN,
        "death": values["death"],
        **({"death_share": values["death_share"]} if "death_share" in values else {}),
        "run": row["run"],
        "tick": row["tick"],
        "energy": float(row["energy"]),
        "behaviour_rollouts": int(
            float(row["sheep_sim_num" if row["species"] == "sheep" else "wolf_sim_num"])
        ),
        "behaviour_label": row["behaviour_label"],
    }


def is_three_way_tie(row, config):
    """Whether all three actions have exactly the same Q over the teacher's rollouts.

    Always judged by NetLogo's rollouts, so that the same rows are drawn for either source.
    """
    q = labels.q_values(
        [row[c][: config["teacher"]["rollouts"]] for c in pipeline.REWARD_COLUMNS]
    )
    return max(q) - min(q) < 1e-9


def draw(rows, size, seed, name, tie_share=None, is_tie=None):
    """`size` rows drawn at random, in the collected order. All rows if size is None.

    With tie_share, rows for which is_tie holds make up that share of the result (rounded), and
    the other rows the rest; each group is drawn at random.
    """
    if size is None:
        return list(rows)
    if len(rows) < size:
        raise ValueError(f"{name}: {len(rows)} examples collected, {size} wanted")
    rng = random.Random(f"{seed}:{name}")
    if tie_share is None:
        keep = set(rng.sample(range(len(rows)), size))
    else:
        ties = [i for i, r in enumerate(rows) if is_tie(r)]
        others = [i for i, r in enumerate(rows) if not is_tie(r)]
        n_ties = round(size * tie_share)
        if len(ties) < n_ties or len(others) < size - n_ties:
            raise ValueError(
                f"{name}: {len(ties)} ties and {len(others)} other examples collected,"
                f" {n_ties} and {size - n_ties} wanted"
            )
        keep = set(rng.sample(ties, n_ties)) | set(rng.sample(others, size - n_ties))
    return [r for i, r in enumerate(rows) if i in keep]


def contested_rows(data_dir, settings, species):
    """The states with contested grass that the config adds to a set from the worlds of a trained
    model, or none. Their ids start with "play-", so that they differ from those of the set."""
    source = (settings.get("contested") or {}).get(species)
    if not source:
        return []
    return [
        r | {"id": f"play-{r['id']}", "run": f"play-{r['run']}"}
        for r in pipeline.read_rows(data_dir / source["states"])
        if contest.is_contested(r["view"], float(r["heading"]), source["gap"])
    ]


def entropy(p):
    return -sum(x * math.log(x) for x in p if x > 0)


def stats(records):
    """The numbers of the data set report for one species and set."""
    n = len(records)
    share = lambda count: count / n
    label_counts = collections.Counter(r["label"] for r in records)
    best_counts = collections.Counter(
        r["best"][0] for r in records if len(r["best"]) == 1
    )
    clear = [r for r in records if r["clear"]]
    return {
        "examples": n,
        "episodes": len({r["run"] for r in records}),
        "labels": {name: share(label_counts[name]) for name in labels.LABELS},
        "best": {name: share(best_counts[name]) for name in labels.LABELS},
        "ties": share(sum(len(r["best"]) > 1 for r in records)),
        "three_way_ties": share(sum(len(r["best"]) == 3 for r in records)),
        "clear": share(len(clear)),
        "death": share(sum(r["death"] for r in records)),
        "entropy": statistics.fmean(entropy(r["target"]) for r in records),
        "label_is_best": share(sum(r["label"] in r["best"] for r in records)),
        "label_is_best_clear": (
            sum(r["label"] in r["best"] for r in clear) / len(clear)
        )
        if clear
        else float("nan"),
        "behaviour_rollouts": dict(
            sorted(
                collections.Counter(r["behaviour_rollouts"] for r in records).items()
            )
        ),
        "energy_median": statistics.median(r["energy"] for r in records),
    }


def report_lines(table, collected):
    """Markdown for the report: table[(species, set)] = stats, collected[(species, set)] = count."""
    pct = lambda x: f"{100 * x:.1f}%"
    three = lambda d: " / ".join(f"{100 * d[name]:.0f}%" for name in labels.LABELS)
    lines = [
        "| Species | Set | Examples (collected) | Episodes | Labels left / straight / right | Best action left / straight / right | Exact ties (three-way) | Clear | Death in a rollout | Mean target entropy (nats) | Label is a best action (all / clear) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for (species, set_name), s in table.items():
        lines.append(
            f"| {species} | {set_name} | {s['examples']} ({collected[species, set_name]}) | {s['episodes']} |"
            f" {three(s['labels'])} | {three(s['best'])} | {pct(s['ties'])} ({pct(s['three_way_ties'])}) | {pct(s['clear'])} | {pct(s['death'])} |"
            f" {s['entropy']:.3f} | {pct(s['label_is_best'])} / {pct(s['label_is_best_clear'])} |"
        )
    lines += [
        "",
        "| Species | Set | Examples per behaviour rollouts | Median energy |",
        "|---|---|---|---|",
    ]
    for (species, set_name), s in table.items():
        per = ", ".join(f"{k}: {v}" for k, v in s["behaviour_rollouts"].items())
        lines.append(f"| {species} | {set_name} | {per} | {s['energy_median']:.0f} |")
    return lines


def examples_html(by_species, rows_by_id, config, per_kind=12):
    """A page of cards: ties and states with a death in a rollout, from the training sets."""
    head = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Micro-sims data set examples</title>"
        f"<style>{sample_sheet.STYLE}</style></head><body><h1>Micro-sims data sets: examples (gate G2)</h1>"
    )
    parts = [head]
    for species, records in by_species.items():
        kinds = {
            "exact ties for the best action": [
                r for r in records if len(r["best"]) > 1
            ],
            "a death in at least one rollout": [r for r in records if r["death"]],
            "clear, without a death": [
                r for r in records if r["clear"] and not r["death"]
            ],
        }
        for title, found in kinds.items():
            chosen = random.Random(f"examples:{species}:{title}").sample(
                found, min(per_kind, len(found))
            )
            parts.append(
                f"<h2>{species.capitalize()}, training set: {title} ({len(found)} of {len(records)})</h2>"
            )
            parts.append('<div class="cards">')
            parts += [
                sample_sheet.card(
                    rows_by_id[species][r["id"]] | {"text": r["text"]}, config, r
                )
                for r in chosen
            ]
            parts.append("</div>")
    parts.append("</body></html>")
    return "\n".join(parts)


def output_folder(data_dir, config, proposal):
    """Where the data sets go. A proposal must name a folder of its own."""
    name = config.get("datasets_dir", "datasets")
    if proposal and (data_dir / name).resolve() == (data_dir / "datasets").resolve():
        raise SystemExit(
            f"{proposal} must set datasets_dir to a folder other than datasets"
        )
    return data_dir / name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--sets", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--species", choices=pipeline.SPECIES, action="append")
    ap.add_argument("--proposal", help="a file with the settings that differ")
    args = ap.parse_args()
    config = pipeline.load_config(args.config, args.proposal)
    data_dir = pipeline.ROOT / config["data_dir"]
    out_dir = output_folder(data_dir, config, args.proposal)
    table, collected, train_records, rows_by_id = {}, {}, {}, {}
    for species in args.species or pipeline.SPECIES:
        for set_name in args.sets:
            rows = pipeline.read_rows(data_dir / "sets" / set_name / species)
            name = f"{set_name}/{species}"
            settings = config["sets"][set_name]
            tie_share = (settings.get("three_way_tie_share") or {}).get(species)
            kept = draw(
                rows,
                pipeline.for_species(settings.get("size"), species),
                config["labels"]["seed"],
                name,
                tie_share,
                lambda r: is_three_way_tie(r, config),
            )
            added = contested_rows(data_dir, settings, species)
            kept += added
            values = teacher_values(kept, config, species)
            records = [record(r, config, v) for r, v in zip(kept, values, strict=True)]
            target = out_dir / species / f"{set_name}.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in records)
            table[species, set_name], collected[species, set_name] = (
                stats(records),
                len(rows),
            )
            if set_name == "train":
                train_records[species] = records
                rows_by_id[species] = {r["id"]: r for r in kept}
            extra = f" and {len(added)} contested ones" if added else ""
            print(
                f"{name}: kept {len(kept) - len(added)} of {len(rows)}{extra} -> {target}"
            )
    if args.proposal:
        shutil.copyfile(args.proposal, out_dir / "proposal.yaml")
    (out_dir / "report.md").write_text("\n".join(report_lines(table, collected)) + "\n")
    if train_records:
        (out_dir / "examples.html").write_text(
            examples_html(train_records, rows_by_id, config)
        )
    print((out_dir / "report.md").read_text())


if __name__ == "__main__":
    main()
