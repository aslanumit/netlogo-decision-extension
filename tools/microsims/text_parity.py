"""Check that the model's NetLogo text view equals the Python one, character for character.

Usage: python -m tools.microsims.text_parity [--sets val] [--species sheep] [--ticks 20]

The models are trained on prompts that textview.py builds from the rows' view column; in the
simulation the Decision model builds them itself (DECISION-TEXT). One headless NetLogo run writes
two files, which are compared here:

- rows.csv: the text view of every collected row of the sets, from the row's own view column.
- live.csv: what the animals of a short run would send, for both species: the prompt of the
  extension (DECISION:PROMPT) next to the values that prompts.py builds a training prompt from.

It needs NetLogo and the built extension (sbt package), but no model or server, and it collects no
training data. Output goes to <data_dir>/text-parity/, which every run replaces.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from xml.sax.saxutils import escape

from tools.microsims import pipeline, prompts, textview

LIVE_COLUMNS = (
    "tick", "who", "species", "energy", "heading", "vision", "view", "prompt",
)  # fmt: skip


def constants(config):
    """The model's settings that shape a decision's text, as NetLogo source text."""
    view, world = config["text_view"], config["world"]
    string = pipeline.netlogo_string
    return {
        "show-micro-sims": string("none"),
        "sheep-brain": string("random"),
        "wolf-brain": string("random"),
        "collect?": "false",
        "sheep-vision": world["vision"],
        "wolf-vision": world["vision"],
        "sheep-prompt-template": string(config["prompt"]["sheep"]),
        "wolf-prompt-template": string(config["prompt"]["wolf"]),
        "send-snapshot?": "true" if prompts.sends_picture(config) else "false",
        "text-view?": "true" if view["enabled"] else "false",
        "sheep-text-animals": view["sheep"]["animal_limit"],
        "sheep-text-facing": string(view["sheep"]["facing"]),
        "sheep-text-grass-radius": view["sheep"]["grass_radius"],
        "wolf-text-animals": view["wolves"]["animal_limit"],
        "wolf-text-facing": string(view["wolves"]["facing"]),
        "wolf-text-grass-radius": view["wolves"]["grass_radius"],
    }


def experiment_xml(config, folder, ticks):
    """A BehaviorSpace file whose setup commands write rows.csv and live.csv."""
    path = lambda name: pipeline.netlogo_string(str(folder / name))
    setup = f"""file-open {path("rows.csv")}
foreach csv:from-file {path("input.csv")} [ row ->
  file-print csv:to-row (list (item 0 row)
    (text-view (read-from-string item 1 row) (item 2 row) (item 3 row) (item 4 row) (item 5 row) (item 6 row)))
]
file-close
random-seed 1
setup
file-open {path("live.csv")}
repeat {int(ticks)} [
  ask (turtle-set sheep wolves) [
    let seen ifelse-value is-a-sheep? self [ sheep-vision ] [ wolf-vision ]
    describe-self seen
    file-print csv:to-row (list ticks who (word breed) energy heading seen (view-data seen) decision:prompt)
  ]
  go
]
file-close"""
    values = "\n".join(
        f"      {pipeline.value_set(k, [v])}" for k, v in constants(config).items()
    )
    return f"""<?xml version="1.0" encoding="utf-8"?>
<!-- Written by tools/microsims/text_parity.py. -->
<experiments>
  <experiment name="parity" repetitions="1" sequentialRunOrder="true" runMetricsEveryStep="false" timeLimit="1">
    <setup>{escape(setup)}</setup>
    <go>stop</go>
    <metrics><metric>ticks</metric></metrics>
    <constants>
{values}
    </constants>
  </experiment>
</experiments>
"""


def write_input(rows, config, file):
    """One line per collected row: id, view, heading, species and the species' settings."""
    with open(file, "w", newline="") as f:
        writer = csv.writer(f)
        for r in rows:
            settings = config["text_view"][r["species"]]
            view = json.dumps([r["view"][k] for k in pipeline.VIEW_PARTS])
            writer.writerow(
                [
                    r["id"],
                    view.replace(",", " "),
                    r["heading"],
                    r["species"],
                    settings["animal_limit"],
                    settings["facing"],
                    settings["grass_radius"],
                ]
            )


def read_csv(file):
    with open(file, newline="") as f:
        return list(csv.reader(f))


def row_pairs(rows, output, config):
    """(id, expected, NetLogo's text) for the collected rows."""
    if len(rows) != len(output):
        raise ValueError(f"{len(rows)} rows went in, {len(output)} texts came back")
    for r, (name, text) in zip(rows, output, strict=True):
        if name != r["id"]:
            raise ValueError(f"expected the text of {r['id']}, got that of {name}")
        settings = config["text_view"][r["species"]]
        expected = textview.render(
            r["view"], float(r["heading"]), r["species"], settings
        )
        yield name, expected, text


def live_pairs(output, config):
    """The same for the animals of the short run, with the extension's whole prompts."""
    for record in output:
        r = dict(zip(LIVE_COLUMNS, record, strict=True))
        r["view"] = pipeline.parse_view(r["view"])
        name = f"tick {r['tick']}, {r['species']} {r['who']}"
        yield name, f"{prompts.build(r, config)}\nAnswer:", r["prompt"]


def report(title, pairs):
    """Prints how many texts are equal and the first differences. Returns the number that differ."""
    pairs = list(pairs)
    different = [p for p in pairs if p[1] != p[2]]
    print(f"{title}: {len(pairs) - len(different)} of {len(pairs)} texts are equal")
    for name, expected, got in different[:5]:
        a, b = expected.split("\n"), got.split("\n")
        i = next(
            (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
            min(len(a), len(b)),
        )
        print(f"  {name}, line {i + 1}:")
        print(f"    Python:  {a[i] if i < len(a) else '(no line)'}")
        print(f"    NetLogo: {b[i] if i < len(b) else '(no line)'}")
    return len(different)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--sets", nargs="+", default=["val"])
    ap.add_argument("--species", choices=pipeline.SPECIES, action="append")
    ap.add_argument("--ticks", type=int, default=20)
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    data = (pipeline.ROOT / config["data_dir"]).resolve()
    model = (pipeline.ROOT / config["model"]).resolve()
    rows = {
        (s, species): pipeline.read_rows(data / "sets" / s / species)
        for s in args.sets
        for species in args.species or pipeline.SPECIES
    }
    folder = data / "text-parity"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    write_input(
        [r for part in rows.values() for r in part], config, folder / "input.csv"
    )
    experiment = folder / "experiment.xml"
    experiment.write_text(experiment_xml(config, folder, args.ticks))
    pipeline.install_extension(model)
    with open(folder / "netlogo.log", "w") as log:
        subprocess.run(
            [
                config["netlogo"],
                "--model",
                str(model),
                "--setup-file",
                str(experiment),
                "--experiment",
                "parity",
                "--threads",
                "1",
                "--table",
                str(folder / "table.csv"),
            ],
            check=True,
            env=dict(os.environ, JAVA_HOME=config["java_home"]),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    for name in ("rows.csv", "live.csv"):
        if not (folder / name).is_file():
            sys.exit(f"NetLogo did not write {name}; see {folder / 'netlogo.log'}")
    output, different, start = read_csv(folder / "rows.csv"), 0, 0
    for (s, species), part in rows.items():
        texts = output[start : start + len(part)]
        different += report(f"{s}/{species}", row_pairs(part, texts, config))
        start += len(part)
    different += report("live run", live_pairs(read_csv(folder / "live.csv"), config))
    if different:
        sys.exit(f"{different} texts differ")


if __name__ == "__main__":
    main()
