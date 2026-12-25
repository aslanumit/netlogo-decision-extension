"""Bookkeeping for training runs and their evaluations: no run or result overwrites another, and a
run folder records what the model was trained on.

A run folder (<data_dir>/models/<name>/) gets a run.json before training starts. It holds the
config parts that shape the prompt, the label rule, the training settings, the chat template and
the hashes of the training files. evaluate_mlx compares the prompt settings with the current config, because the
data sets are rebuilt in place: a model must be measured on prompts built the way its training
prompts were.
"""

import datetime
import hashlib
import json
from pathlib import Path

from tools.microsims import prompts, training_files

RUN_FILE = "run.json"
# What a finished or started run leaves in its folder.
RUN_TRACES = ("train.log", "progress.jsonl", "weights.safetensors", RUN_FILE)


def prompt_settings(config):
    """The config parts that decide what a prompt looks like."""
    return {
        "prompt": config["prompt"],
        "snapshot": config["snapshot"],
        "vision": config["world"]["vision"],
        "text_view": config.get("text_view"),
    }


def species_part(settings, species):
    """What of the prompt settings a species' model depends on. The other species' prompt can
    change without making this one's models unusable."""
    prompt, view = settings["prompt"], settings.get("text_view") or {}
    return {
        "prompt": {
            "template": prompt.get(prompts.TEMPLATES[species]),
            "values": (prompt.get("values") or {}).get(species),
            "labels": prompt.get("labels"),
        },
        "snapshot": settings["snapshot"],
        "vision": settings["vision"],
        "text_view": {"enabled": view.get("enabled"), species: view.get(species)},
    }


def file_record(path):
    """The SHA-256 and the number of lines of a file."""
    digest, rows = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for line in f:
            digest.update(line)
            rows += 1
    return {"sha256": digest.hexdigest(), "rows": rows}


def run_record(config, species, training_dir, command):
    """What a run folder records about a training run before it starts."""
    return {
        "species": species,
        "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "prompt_settings": prompt_settings(config),
        "labels": config["labels"],
        "teacher": config["teacher"],
        "training": config["training"],
        "chat_template": training_files.PLAIN_TEMPLATE,
        "files": {
            name: file_record(Path(training_dir) / name)
            for name in ("train.jsonl", "valid.jsonl")
        },
        "command": command,
    }


def check_new_run_folder(out_dir):
    """Raise if the folder already holds a run: every run gets a folder of its own."""
    found = [name for name in RUN_TRACES if (Path(out_dir) / name).exists()]
    if found:
        raise SystemExit(
            f"{out_dir} already holds a run ({', '.join(found)}). "
            "Choose another --name; runs are not overwritten."
        )


def write_run_record(out_dir, record):
    with open(Path(out_dir) / RUN_FILE, "w") as f:
        json.dump(record, f, indent=2)
        f.write("\n")


def adapter_file(adapter, checkpoint=None):
    """The weights to load: a run folder (its final weights), a step of it, or a weights file."""
    path = Path(adapter)
    if checkpoint is None:
        return path
    if not path.is_dir():
        raise SystemExit("--checkpoint needs --adapter to be a run folder")
    file = path / f"{checkpoint:07d}_weights.safetensors"
    if not file.exists():
        raise SystemExit(f"{file} does not exist (the trainer saves every 500 steps)")
    return file


def run_folder(adapter):
    path = Path(adapter)
    return path if path.is_dir() else path.parent


def prompt_mismatch(adapter, config):
    """Why the run's prompts differ from the current config's, or None if they match.

    A run folder without run.json (a run from before this check) gives a message too.
    """
    file = run_folder(adapter) / RUN_FILE
    if not file.exists():
        return f"{file} is missing, so the prompts this model was trained on are not recorded"
    with open(file) as f:
        record = json.load(f)
    trained = species_part(record["prompt_settings"], record["species"])
    now = species_part(prompt_settings(config), record["species"])
    differing = [key for key in now if trained.get(key) != now[key]]
    if differing:
        return (
            f"the model in {run_folder(adapter)} was trained with other prompt settings "
            f"({', '.join(differing)}) than the current config and data sets"
        )
    return None


def evaluation_name(adapter, checkpoint=None):
    """The default name of an evaluation: base, the run's name, or the run's name and step."""
    if adapter is None:
        return "base"
    name = run_folder(adapter).name
    return name if checkpoint is None else f"{name}-step{checkpoint}"


def check_new_output(stem, overwrite):
    """Raise if the evaluation's files exist and may not be overwritten."""
    existing = [
        str(p) for p in (Path(f"{stem}.jsonl"), Path(f"{stem}.json")) if p.exists()
    ]
    if existing and not overwrite:
        raise SystemExit(
            f"{existing[0]} exists. Choose another --name, or pass --overwrite to replace it."
        )
