"""Run the Decision model with sheep that choose in different ways, on the same seeds (plan Task 8).

Usage: python -m tools.microsims.simulate --name trial --run data/micro-sims/models/sheep-decay
           [--arms random rollouts model] [--ticks 200] [--repetitions 1] [--world-size 35]
           [--collect-probability 0.05] [--temperature 0.3] [--seed-base 400000]

Arms: "random" (a random move), "rollouts" (the library's micro-simulations, --rollouts of
--length ticks) and "model" (the exported model of --run). The wolves always move at random.
Repetition i of every arm starts from seed 400000 + i, which no data set uses. States that are
collected for training need other seeds (--seed-base), so that no model is trained on the worlds
that it is compared in.

--world-size N runs all arms in a world of N x N patches (odd; the model's own is 51 x 51), with the
model's starting numbers of sheep and wolves scaled to its area. A model's time grows with the
number of sheep, so a smaller world is faster; its populations are not those of the full one.

--temperature T makes the model's sheep draw their move from its probabilities, raised to 1 / T,
instead of always taking the most probable one (0, the default).

--collect-probability P saves the situation of each sheep and tick with this chance, from the
config's episodes.collect_from_tick on, to <name>/states-<arm>/ in the format of collect.py: the
states that these sheep get into, with the move they chose. NetLogo's rollouts in the rows are only
a formality (one per action); score the states with the teacher outside NetLogo (teacher.py).

Each arm is one headless NetLogo run that writes <data_dir>/simulations/<name>/<arm>.csv with one
row per tick; an existing <name> is not replaced. A model runs the GPU for a long time, and with
its lid closed this Mac overheats: the model arm stops between two ticks while the lid is closed.
NetLogo's `wait` keeps a processor core busy, so NetLogo first says that it waits (the file
"waiting") and is then frozen, with its llama-server, until the lid opens. No request is under way
at that point, so none can time out.
"""

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

from tools.microsims import pipeline, prompts, runs, text_parity

ARMS = ("random", "rollouts", "model")
SEED_BASE = 400000
METRICS = (
    "count sheep", "count wolves", "grass", "timer",
    "sheep-efficiency-weighted-sum", "total-sheep-actions",
    "sheep-escape-efficiency-weighted-sum", "total-wolf-actions",
)  # fmt: skip


def world_of(model, size):
    """A world of size x size patches: its largest coordinate, and the starting numbers of animals
    at the density of the model's own world and sliders."""
    widgets = ET.parse(model).getroot().find("widgets")
    view = widgets.find("view")
    low, high = (int(view.get(k)) for k in ("minPxcor", "maxPxcor"))
    if size < 3 or size % 2 == 0 or low != -high:
        raise SystemExit("--world-size has to be odd, with the origin in the centre")
    share = size**2 / (high - low + 1) ** 2
    sliders = {w.get("variable"): w.get("default") for w in widgets.findall("slider")}
    names = ("initial-number-sheep", "initial-number-wolves")
    return size // 2, {k: math.floor(float(sliders[k]) * share + 0.5) for k in names}


def collection(config, folder, probability):
    """The settings that save the sheep's states into the folder, as NetLogo source text."""
    return {
        "collect?": "true",
        "collect-species": pipeline.netlogo_string("sheep"),
        "collect-probability": probability,
        "collect-from-tick": config["episodes"]["collect_from_tick"],
        "collect-dir": pipeline.netlogo_string(str(folder)),
        "teacher-rollouts": 1,
        "teacher-length": config["teacher"]["length"],
    }


def constants(config, arm, args):
    """The model's settings for one arm, as NetLogo source text."""
    string, world, snapshot = (
        pipeline.netlogo_string,
        config["world"],
        config["snapshot"],
    )
    settings = text_parity.constants(config) | {
        "sheep-death-penalty": world["death_penalty"],
        "wolf-death-penalty": world["death_penalty"],
        "animal-shapes": string(snapshot["animal_shapes"]),
        "snapshot-orientation": string(snapshot["orientation"]),
        "highlight-self": string(snapshot["highlight"]),
        "pick-temperature": 0,
    }
    if arm == "rollouts":
        settings |= {
            "sheep-brain": string("micro-sims"),
            "sheep-sim-num": args.rollouts,
            "sheep-sim-length": args.length,
        }
    if arm == "model":
        export = json.loads((args.run / "export.json").read_text())
        settings |= {
            "sheep-brain": string("decision model"),
            "decision-model": string(export["gguf"]),
            "pick-temperature": args.temperature,
        }
        if prompts.sends_picture(config):
            projector = str(Path(config["export"]["projector"]).expanduser())
            settings["decision-projector"] = string(projector)
    return settings


def experiment_xml(
    settings, ticks, repetitions, folder, half=None, seed_base=SEED_BASE
):
    """The BehaviorSpace file of one arm. Between two ticks the run waits while <folder>/pause
    exists, and writes <folder>/waiting when it does. half: the largest coordinate of the world, or
    None for the model's own."""
    pause, waiting = (
        pipeline.netlogo_string(str(folder / name)) for name in ("pause", "waiting")
    )
    wait = f"""while [ file-exists? {pause} ] [
  if not file-exists? {waiting} [ file-open {waiting} file-print "" file-close ]
  wait 1
]
go"""
    resize = (
        "" if half is None else f"resize-world {-half} {half} {-half} {half}\n"
    )  # before `setup`, which fills the world
    values = "\n".join(pipeline.value_set(k, [v]) for k, v in settings.items())
    metrics = "".join(f"<metric>{m}</metric>" for m in METRICS)
    return f"""<?xml version="1.0" encoding="utf-8"?>
<!-- Written by tools/microsims/simulate.py. -->
<experiments>
<experiment name="arm" repetitions="{int(repetitions)}" sequentialRunOrder="true" runMetricsEveryStep="true" timeLimit="{int(ticks)}">
<setup>{resize}random-seed ({int(seed_base)} + behaviorspace-run-number)
setup
reset-timer</setup>
<go>{escape(wait)}</go>
<metrics>{metrics}</metrics>
<constants>
{values}
</constants>
</experiment>
</experiments>
"""


def lid_closed():
    """Whether this Mac's lid is closed; False where that cannot be asked."""
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-k", "AppleClamshellState", "-d", "1"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return '"AppleClamshellState" = Yes' in out


class Pause:
    """Stops an arm between two ticks while the lid is closed. group: NetLogo's process group."""

    def __init__(self, folder, group=None):
        self.request, self.waiting = folder / "pause", folder / "waiting"
        self.group, self.frozen = group, False

    def signal(self, number):
        if self.group is not None:
            os.killpg(self.group, number)

    def update(self, closed):
        """One step: ask NetLogo to wait, freeze it once it does, or let it go on."""
        if closed and not self.request.exists():
            self.request.touch()
            say("lid closed: stopping after this tick")
        elif closed and self.waiting.exists() and not self.frozen:
            self.signal(signal.SIGSTOP)
            self.frozen = True
            say("stopped")
        elif not closed and self.request.exists():
            self.request.unlink()
            self.waiting.unlink(missing_ok=True)
            if self.frozen:
                self.signal(signal.SIGCONT)
                self.frozen = False
            say("lid open: running")


def say(text):
    print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)


def run_arm(config, model, folder, arm, args):
    experiment = folder / f"{arm}.xml"
    settings, half = constants(config, arm, args), None
    if args.world_size:
        half, animals = world_of(model, args.world_size)
        settings |= animals
    if args.collect_probability:
        states = folder / f"states-{arm}"
        (states / "img").mkdir(parents=True)
        settings |= collection(config, states, args.collect_probability)
    experiment.write_text(
        experiment_xml(
            settings, args.ticks, args.repetitions, folder, half, args.seed_base
        )
    )
    command = [
        config["netlogo"], "--model", str(model), "--setup-file", str(experiment),
        "--experiment", "arm", "--threads", "1", "--table", str(folder / f"{arm}.csv"),
    ]  # fmt: skip
    pause = Pause(folder)
    if arm == "model":
        pause.update(lid_closed())  # before the start, so that no tick runs first
    with open(folder / f"{arm}.log", "w") as log:
        process = subprocess.Popen(
            command,
            env=dict(os.environ, JAVA_HOME=config["java_home"]),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # a process group of its own, which holds the server too
        )
    pause.group = process.pid
    try:
        while process.poll() is None:
            if arm == "model":
                pause.update(lid_closed())
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    finally:
        if process.poll() is None:  # this script was stopped
            pause.signal(signal.SIGTERM)
            pause.signal(signal.SIGCONT)
            process.wait(timeout=30)
        pause.request.unlink(missing_ok=True)
        pause.waiting.unlink(missing_ok=True)
    if process.returncode:
        raise SystemExit(f"NetLogo failed, see {folder / f'{arm}.log'}")


def read_table(file):
    """The rows of a BehaviorSpace table, one dict of numbers per run and tick.

    The table of a run that is going on or was ended early can stop in the middle of a row (NetLogo
    writes it in blocks, a few ticks behind); that row is left out.
    """
    with open(file, newline="") as f:
        rows = list(csv.reader(f))
    start = next(i for i, r in enumerate(rows) if r and r[0] == "[run number]")
    keep = ("[run number]", "[step]", *METRICS)
    columns = [rows[start].index(k) for k in keep]
    table = [
        {k: float(r[c]) for k, c in zip(keep, columns, strict=True)}
        for r in rows[start + 1 :]
        if len(r) == len(rows[start])
    ]
    return sorted(table, key=lambda r: (r["[run number]"], r["[step]"]))


def summarize(table, seed_base=SEED_BASE):
    """Per run: the efficiencies over all actions, and the populations."""
    result = []
    for run in sorted({r["[run number]"] for r in table}):
        rows = [r for r in table if r["[run number]"] == run]
        last, second_half = rows[-1], rows[len(rows) // 2 :]
        result.append(
            {
                "seed": seed_base + int(run),
                "ticks": int(last["[step]"]),
                "sheep_efficiency": last["sheep-efficiency-weighted-sum"]
                / max(last["total-sheep-actions"], 1),
                "escape_efficiency": last["sheep-escape-efficiency-weighted-sum"]
                / max(last["total-wolf-actions"], 1),
                "sheep": sum(r["count sheep"] for r in second_half) / len(second_half),
                "wolves": sum(r["count wolves"] for r in second_half)
                / len(second_half),
                "sheep_at_the_end": int(last["count sheep"]),
                "sheep_actions": int(last["total-sheep-actions"]),
                "seconds": last["timer"],
            }
        )
    return result


def markdown(arms):
    """One line per arm and run; arms maps a name to its summarize result."""
    lines = [
        "| Sheep | Seed | Ticks | Sheep efficiency | Escape efficiency | Mean sheep, second half | Mean wolves, second half | Sheep at the end | Sheep actions | Seconds |",
        "|" + "---|" * 10,
    ]
    for arm, results in arms.items():
        lines += [
            f"| {arm} | {r['seed']} | {r['ticks']} | {r['sheep_efficiency']:.3f} |"
            f" {r['escape_efficiency']:.3f} | {r['sheep']:.1f} | {r['wolves']:.1f} |"
            f" {r['sheep_at_the_end']} | {r['sheep_actions']} | {r['seconds']:.0f} |"
            for r in results
        ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", type=Path, help="the model's run folder")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    ap.add_argument("--ticks", type=int, default=200)
    ap.add_argument("--repetitions", type=int, default=1)
    ap.add_argument("--world-size", type=int, help="patches per side (odd)")
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--collect-probability", type=float, default=0)
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument("--rollouts", type=int, default=20)
    ap.add_argument("--length", type=int, default=3)
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    if "model" in args.arms:
        if args.run is None:
            raise SystemExit("the arm 'model' needs --run")
        problem = runs.prompt_mismatch(args.run, config)
        if problem:
            raise SystemExit(problem)
        if not (args.run / "export.json").exists():
            raise SystemExit(f"{args.run} has no export.json: run export_gguf first")
    model = (pipeline.ROOT / config["model"]).resolve()
    folder = (pipeline.ROOT / config["data_dir"] / "simulations" / args.name).resolve()
    if folder.exists():
        raise SystemExit(f"{folder} exists. Choose another --name.")
    if args.world_size:
        world_of(model, args.world_size)  # refuses a size that cannot be used
    folder.mkdir(parents=True)
    pipeline.install_extension(model)
    results = {}
    for arm in args.arms:
        run_arm(config, model, folder, arm, args)
        table = read_table(folder / f"{arm}.csv")
        results[arm] = summarize(table, args.seed_base)
        say(f"{arm} finished")
    (folder / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(markdown(results))


if __name__ == "__main__":
    main()
