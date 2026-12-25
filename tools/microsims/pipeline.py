"""Shared parts of the micro-sims data pipeline: the config, BehaviorSpace files, NetLogo runs and
the rows that the model's collection mode writes."""

import csv
import datetime
import filecmp
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import quoteattr

import yaml

ROOT = Path(__file__).resolve().parents[2]
SPECIES = ("sheep", "wolves")

# The columns of rows-<run>.csv, in the order of collect-example in the model.
COLUMNS = [
    "id", "run", "tick", "who", "species", "energy", "xcor", "ycor", "heading",
    "vision", "death_penalty", "teacher_length", "teacher_rollouts",
    "sheep_brain", "sheep_sim_num", "sheep_sim_length", "wolf_brain", "wolf_sim_num", "wolf_sim_length",
    "behaviour_label", "picture", "text", "rewards_left", "rewards_straight", "rewards_right",
    "view",
]  # fmt: skip
VIEW_PARTS = ("offset", "wolves", "sheep", "grass", "bare")
REWARD_COLUMNS = ("rewards_left", "rewards_straight", "rewards_right")


def merged(base, changes):
    """The settings with the changes put over them; a mapping is merged key by key."""
    if not isinstance(base, dict) or not isinstance(changes, dict):
        return changes
    return base | {k: merged(base.get(k), v) for k, v in changes.items()}


def load_config(path, proposal=None):
    """The config; with a proposal file, the config with the proposal's keys put over it."""
    with open(path) as f:
        config = yaml.safe_load(f)
    if proposal is None:
        return config
    with open(proposal) as f:
        return merged(config, yaml.safe_load(f))


def for_species(setting, species):
    """The value of a setting that the config gives as one value or per species."""
    return setting[species] if isinstance(setting, dict) else setting


def netlogo_string(text):
    """A NetLogo string literal for the text."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def value_set(variable, values):
    """One enumeratedValueSet element; values are NetLogo source text."""
    inner = "".join(f"<value value={quoteattr(str(v))}></value>" for v in values)
    return f"<enumeratedValueSet variable={quoteattr(variable)}>{inner}</enumeratedValueSet>"


def experiment_xml(config, set_name, species, out_dir):
    """The BehaviorSpace file that collects one data set for one species."""
    if species not in SPECIES:
        raise ValueError(f"unknown species: {species}")
    s = config["sets"][set_name]
    world, episodes = config["world"], config["episodes"]
    own, other = ("sheep", "wolf") if species == "sheep" else ("wolf", "sheep")
    probability = s["collect_probability"]
    constants = {
        "show-micro-sims": netlogo_string("none"),
        "animal-shapes": netlogo_string(config["snapshot"]["animal_shapes"]),
        "snapshot-orientation": netlogo_string(config["snapshot"]["orientation"]),
        "highlight-self": netlogo_string(config["snapshot"]["highlight"]),
        "sheep-vision": world["vision"],
        "wolf-vision": world["vision"],
        "sheep-death-penalty": world["death_penalty"],
        "wolf-death-penalty": world["death_penalty"],
        f"{own}-brain": netlogo_string("micro-sims"),
        f"{other}-brain": netlogo_string("random"),
        f"{own}-sim-length": episodes["behaviour_length"],
        "collect?": "true",
        "collect-species": netlogo_string(species),
        "collect-probability": for_species(probability, species),
        "collect-from-tick": episodes["collect_from_tick"],
        "teacher-rollouts": s.get("teacher_rollouts", config["teacher"]["rollouts"]),
        "teacher-length": config["teacher"]["length"],
        "collect-dir": netlogo_string(str(out_dir)),
        "sheep-prompt-template": netlogo_string(config["prompt"]["sheep"]),
        "wolf-prompt-template": netlogo_string(config["prompt"]["wolf"]),
    }
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f"<!-- Written by tools/microsims/pipeline.py from the config: set {set_name}, {species}. -->",
        "<experiments>",
        (
            f'  <experiment name="collect" repetitions="{int(s["repetitions"])}" sequentialRunOrder="true"'
            f' runMetricsEveryStep="false" timeLimit="{int(s["ticks"])}">'
        ),
        f"    <setup>random-seed ({int(s['seed_base'])} + behaviorspace-run-number)\nsetup</setup>",
        "    <go>go</go>",
        "    <postRun>file-close-all</postRun>",
        "    <metrics><metric>count sheep</metric><metric>count wolves</metric></metrics>",
        "    <constants>",
        *[f"      {value_set(k, [v])}" for k, v in constants.items()],
        "    </constants>",
        "    <subExperiments>",
        "      <subExperiment>",
        f"        {value_set(f'{own}-sim-num', episodes['behaviour_rollouts'])}",
        "      </subExperiment>",
        "    </subExperiments>",
        "  </experiment>",
        "</experiments>",
    ]
    return "\n".join(lines) + "\n"


def install_extension(model):
    """Copies the built extension next to the model, where NetLogo looks for it. Files that are
    already the same are left alone: another simulation may be using them."""
    target = model.parent / "decision"
    target.mkdir(exist_ok=True)
    jars = [ROOT / "decision.jar", *sorted(ROOT.glob("minimal-json-*.jar"))]
    if not jars[0].is_file() or len(jars) < 2:
        raise FileNotFoundError(
            "decision.jar or minimal-json jar missing in the repository root: run sbt package"
        )
    for jar in jars:
        copy = target / jar.name
        if not copy.is_file() or not filecmp.cmp(jar, copy, shallow=False):
            shutil.copyfile(jar, copy)


def sibling(folder, kind):
    """An unused name next to the folder: <folder>.<kind>-<time>."""
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return folder.with_name(f"{folder.name}.{kind}-{stamp}")


def check_collection(config, set_name, out_dir):
    """Raise unless every episode finished and every example has its picture."""
    s = config["sets"][set_name]
    wanted = int(s["repetitions"]) * len(config["episodes"]["behaviour_rollouts"])
    with open(out_dir / "table.csv", newline="") as f:
        table = list(csv.reader(f))
    header = next(
        (i for i, line in enumerate(table) if line[:1] == ["[run number]"]), len(table)
    )
    finished = {line[0] for line in table[header + 1 :] if line}
    if len(finished) != wanted:
        raise RuntimeError(
            f"{len(finished)} of {wanted} episodes finished, see netlogo.log"
        )
    rows = read_rows(out_dir)
    if not rows:
        raise RuntimeError("no examples were collected, see netlogo.log")
    missing = sum(not Path(r["picture"]).is_file() for r in rows)
    if missing:
        raise RuntimeError(f"{missing} of {len(rows)} pictures are missing")


def run_collection(config, set_name, species):
    """Runs NetLogo headless for one set and species. Returns the output folder.

    A set that is already there is never deleted: it is renamed to <species>.previous-<time> and
    stays there after a successful run. If anything fails, it gets its name back, and what the
    failed run wrote is kept as <species>.failed-<time>. (The rows hold the full paths of their
    pictures, so a run has to write into the folder with the final name.)
    """
    out_dir = (ROOT / config["data_dir"] / "sets" / set_name / species).resolve()
    model = (ROOT / config["model"]).resolve()
    # everything that can be checked without NetLogo comes before the existing set is touched
    experiment = experiment_xml(config, set_name, species, out_dir)
    for file in (Path(config["netlogo"]), model):
        if not file.is_file():
            raise FileNotFoundError(f"{file} does not exist")
    install_extension(model)
    previous = None
    if out_dir.exists():
        previous = sibling(out_dir, "previous")
        out_dir.rename(previous)
    try:
        run_netlogo(config, model, experiment, out_dir)
        check_collection(config, set_name, out_dir)
    except BaseException:  # also when the user stops it
        if out_dir.exists():
            out_dir.rename(sibling(out_dir, "failed"))
        if previous is not None:
            previous.rename(out_dir)
        raise
    if previous is not None:
        print(f"the set that was there before is kept in {previous}")
    return out_dir


def run_netlogo(config, model, experiment, out_dir):
    """One headless run of the experiment "collect", which writes into out_dir."""
    (out_dir / "img").mkdir(parents=True)
    setup_file = out_dir / "experiment.xml"
    setup_file.write_text(experiment)
    cmd = [
        config["netlogo"], "--model", str(model), "--setup-file", str(setup_file),
        "--experiment", "collect", "--threads", str(config.get("threads", 4)),
        "--table", str(out_dir / "table.csv"),
    ]  # fmt: skip
    env = dict(os.environ, JAVA_HOME=config["java_home"])
    with open(out_dir / "netlogo.log", "w") as log:
        subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)


def parse_rewards(text):
    """A NetLogo list of numbers, as csv:to-row prints it, as floats."""
    return [float(x) for x in text.strip().strip("[]").split()]


def parse_view(text):
    """The surroundings of an example (see VIEW-DATA in the model), or None for an old row.

    offset: the animal's [dx, dy] within its patch; wolves and sheep: [dx, dy, heading] of the
    others; grass and bare: [dx, dy] of patches. All relative to the centre of the animal's patch.
    """
    if not text.strip():
        return None
    parts = json.loads(re.sub(r"\s+", ",", text.strip()))
    if len(parts) != len(VIEW_PARTS):
        raise ValueError(f"a view has {len(parts)} parts, expected {len(VIEW_PARTS)}")
    return dict(zip(VIEW_PARTS, parts, strict=True))


def read_rows(out_dir):
    """All examples of a collection folder, ordered by run, tick and animal."""
    rows = []
    for file in sorted(Path(out_dir).glob("rows-*.csv")):
        with open(file, newline="") as f:
            for record in csv.reader(f):
                if len(record) == len(COLUMNS) - 1:
                    record = [
                        *record,
                        "",
                    ]  # a set collected before the view column existed
                if len(record) != len(COLUMNS):
                    raise ValueError(
                        f"{file}: a row has {len(record)} fields, expected {len(COLUMNS)}"
                    )
                row = dict(zip(COLUMNS, record, strict=True))
                row["view"] = parse_view(row["view"])
                for k in ("run", "tick", "who"):
                    row[k] = int(float(row[k]))
                for k in REWARD_COLUMNS:
                    row[k] = parse_rewards(row[k])
                rows.append(row)
    rows.sort(key=lambda r: (r["run"], r["tick"], r["who"]))
    return rows
