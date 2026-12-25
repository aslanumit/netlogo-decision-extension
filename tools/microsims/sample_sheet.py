"""Build the sample sheet of gate G1: examples per species with snapshot, text, the teacher's
values and the label, in one HTML file.

Usage: python -m tools.microsims.sample_sheet --set sample --n 50 --out <file.html>
"""

import argparse
import base64
import html
import random
from pathlib import Path

from tools.microsims import labels, pipeline, reliability

STYLE = """
:root { color-scheme: light dark; --ink: #191919; --ink2: #666666; --line: #e7e7e7; --bg: #ffffff; --card: #f9f9f9; }
@media (prefers-color-scheme: dark) { :root { --ink: #efefef; --ink2: #9c9c9c; --line: #303030; --bg: #191919; --card: #0b0b0b; } }
body { font: 14px/1.45 system-ui, sans-serif; color: var(--ink); background: var(--bg); margin: 24px auto; max-width: 1320px; padding: 0 16px; }
h1 { font-size: 22px; } h2 { font-size: 18px; margin-top: 32px; } h3 { font-size: 15px; }
pre { background: var(--card); border: 1px solid var(--line); padding: 10px; white-space: pre-wrap; font: 12px/1.4 ui-monospace, monospace; }
table { border-collapse: collapse; } th, td { padding: 3px 10px; text-align: right; border-bottom: 1px solid var(--line); }
th:first-child, td:first-child { text-align: left; } th { color: var(--ink2); font-weight: 500; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(540px, 1fr)); gap: 16px; }
.card { border: 1px solid var(--line); background: var(--card); padding: 12px; display: grid; grid-template-columns: 240px minmax(0, 1fr); gap: 12px; }
.card th, .card td { padding: 3px 6px; }
.card img { width: 240px; height: 240px; image-rendering: auto; }
.card pre { margin: 0 0 8px 0; background: var(--bg); }
.meta { color: var(--ink2); font-size: 12px; margin-top: 6px; }
.tag { display: inline-block; border: 1px solid var(--line); padding: 0 6px; margin-right: 4px; font-size: 12px; }
.best td { font-weight: 600; }
"""


def markdown_table_to_html(lines):
    rows = [
        [c.strip() for c in line.strip().strip("|").split("|")]
        for line in lines
        if line.startswith("|")
    ]
    head, body = rows[0], rows[2:]
    out = [
        "<table><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in head) + "</tr>"
    ]
    out += [
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>"
        for r in body
    ]
    return "".join(out) + "</table>"


def card(row, config, record=None):
    """One example. record: its data set entry, if the values shown should be the entry's."""
    if record and "death_share" in record:
        return offline_card(row, config, record)
    k = config["teacher"]["rollouts"]
    tau = config["labels"]["tau"]
    rewards = [row[c][:k] for c in pipeline.REWARD_COLUMNS]
    q = labels.q_values(rewards)
    se = labels.standard_errors(rewards)
    target = labels.softmax(q, tau)
    penalty, teacher = config["world"]["death_penalty"], config["teacher"]
    deaths = [
        sum(labels.died(x, penalty, teacher["length"], teacher["discount"]) for x in r)
        for r in rewards
    ]
    label = labels.choose_label(
        q,
        pipeline.for_species(config["labels"]["rule"], row["species"]),
        tau,
        labels.rng_for(config["labels"]["seed"], row["id"]),
    )
    tie = sum(v == max(q) for v in q) > 1
    return card_html(
        row,
        q,
        se,
        [str(d) for d in deaths],
        f"deaths in {k}",
        target,
        [f"label: {label}"]
        + (["tie"] if tie else ["clear"] if labels.is_clear(rewards) else []),
    )


def offline_card(row, config, record):
    """A card with the offline teacher's values and, for comparison, those of NetLogo's rollouts."""
    before = labels.q_values([row[c] for c in pipeline.REWARD_COLUMNS])
    return card_html(
        row,
        record["q"],
        record["standard_error"],
        [f"{share:.2%}" for share in record["death_share"]],
        "deaths",
        record["target"],
        [f"label: {record['label']}"] + (["tie"] if len(record["best"]) > 1 else []),
        before,
    )


def card_html(row, q, se, deaths, deaths_title, target, tags, before=None):
    top = max(q)
    picture = base64.b64encode(Path(row["picture"]).read_bytes()).decode()
    lines = []
    for i, name in enumerate(labels.LABELS):
        cls = ' class="best"' if q[i] == top else ""
        old = f"<td>{before[i]:.2f}</td>" if before else ""
        lines.append(
            f"<tr{cls}><td>{name}</td><td>{q[i]:.2f}</td><td>{se[i]:.2f}</td><td>{deaths[i]}</td><td>{target[i]:.3f}</td>{old}</tr>"
        )
    old_title = "<th>Q in NetLogo</th>" if before else ""
    tag_html = "".join(f'<span class="tag">{html.escape(t)}</span>' for t in tags)
    behaviour = (
        row["sheep_sim_num"] if row["species"] == "sheep" else row["wolf_sim_num"]
    )
    return (
        '<div class="card">'
        f'<img alt="snapshot of example {html.escape(row["id"])}" src="data:image/png;base64,{picture}">'
        "<div>"
        f"<pre>{html.escape(row['text'])}\nAnswer:</pre>"
        f"<table><tr><th>action</th><th>Q</th><th>std. error</th><th>{deaths_title}</th><th>target</th>{old_title}</tr>{''.join(lines)}</table>"
        f'<div class="meta">{tag_html} episode animals used {behaviour} rollouts and went {row["behaviour_label"]}'
        f" &middot; example {html.escape(row['id'])} (run-tick-animal)</div>"
        "</div></div>"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--set", required=True, dest="set_name")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    config_text = Path(args.config).read_text()
    config = pipeline.load_config(args.config)
    k = config["teacher"]["rollouts"]

    parts = [
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Micro-sims sample sheet</title><style>{STYLE}</style></head><body>",
        "<h1>Micro-sims sample sheet (gate G1)</h1>",
        (
            f"<p>{args.n} examples per species, drawn at random (seed {args.seed}) from the set <code>{html.escape(args.set_name)}</code>."
            f" Q is the mean discounted reward of the first {k} rollouts per first action; the target is softmax(Q / {config['labels']['tau']});"
            f" the label follows the rule <code>{html.escape(str(config['labels']['rule']))}</code> (sample: drawn from the target; argmax: the best action). Bold rows are the best action."
            " &ldquo;clear&rdquo; means the best action is ahead of the second by more than 3 standard errors.</p>"
        ),
        "<h2>Settings (experiments/micro-sims/config.yaml)</h2>",
        f"<pre>{html.escape(config_text)}</pre>",
    ]
    for species in pipeline.SPECIES:
        rows = pipeline.read_rows(
            pipeline.ROOT / config["data_dir"] / "sets" / args.set_name / species
        )
        chosen = random.Random(args.seed).sample(rows, min(args.n, len(rows)))
        chosen.sort(key=lambda r: (r["run"], r["tick"], r["who"]))
        summary = reliability.summarize(rows, [10, 30, 50, 100], config)
        notes = "".join(
            f"<li>{html.escape(line[2:])}</li>"
            for line in summary
            if line.startswith("- ")
        )
        parts += [
            f"<h2>{species.capitalize()}: {len(chosen)} of {len(rows)} examples</h2>",
            "<h3>How reliable is the teacher? Two independent sets of K rollouts per action</h3>",
            markdown_table_to_html(summary),
            f"<ul>{notes}</ul>",
            '<div class="cards">',
            *[card(r, config) for r in chosen],
            "</div>",
        ]
    parts.append("</body></html>")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
