"""Write the training files for mlx-vlm and the base model folder with the plain layout.

For each species: <data_dir>/training/<species>/train.jsonl and valid.jsonl (rows with `messages`
and, if the config's snapshot.send is on, `images`, as `mlx_vlm.train` reads them). The base folder
is a copy of the Hugging Face snapshot (links to its files) with one change: a chat template that
renders a row as

    {text}\\nAnswer: {label}

with a vision block (<|vision_start|><|image_pad|><|vision_end|>) in front if there is a picture.
This is the prompt the decision extension sends, followed by the label. "Answer:" belongs to the
user's turn, so with --train-on-completions the loss covers the label's one token and nothing else.

The trainer cannot weight examples. To make dangerous states count more, train.jsonl holds them
training.danger_repeat times (see `repeat_danger`); valid.jsonl holds every state once.

Usage: python -m tools.microsims.training_files [--species sheep]
"""

import argparse
import json
import random
from pathlib import Path

from tools.microsims import labels, pipeline, prompts

PLAIN_TEMPLATE = (
    "{%- for message in messages -%}{%- if message.role == 'user' -%}"
    "{%- if message.content is string -%}{{ message.content }}{%- else -%}"
    "{%- for item in message.content -%}{%- if item.type == 'image' -%}"
    "<|vision_start|><|image_pad|><|vision_end|>{%- elif item.type == 'text' -%}{{ item.text }}"
    "{%- endif -%}{%- endfor -%}{%- endif -%}{{ '\\nAnswer:' }}{%- elif message.role == 'assistant' -%}"
    "{%- if message.content is string -%}{{ message.content }}{%- else -%}"
    "{%- for item in message.content -%}{{ item.text }}{%- endfor -%}{%- endif -%}"
    "{%- endif -%}{%- endfor -%}"
)


def answer(label):
    """What the model has to write after "Answer:"; with its space, a label is one token."""
    return f" {label}"


def training_row(record, picture=False):
    """One row for mlx_vlm.train from a data set record, with or without its picture."""
    return {
        "id": record["id"],
        "label": record["label"],
        **({"images": [record["picture"]]} if picture else {}),
        "messages": [
            {
                "role": "user",
                "content": [
                    *([{"type": "image"}] if picture else []),
                    {"type": "text", "text": record["text"]},
                ],
            },
            {"role": "assistant", "content": answer(record["label"])},
        ],
    }


def read_records(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def is_dangerous(record, spread):
    """Whether the moves differ in how often the animal dies in the teacher's rollouts."""
    shares = record["death_share"]
    return max(shares) - min(shares) >= spread


def repeat_danger(records, times, spread):
    """All records once, then the dangerous ones again until they are there `times` times.

    The copies come after all the others because the trainer pairs rows of equal length in the
    order of the file: this way the copies of a state are rarely in the same batch.
    """
    dangerous = [r for r in records if is_dangerous(r, spread)]
    return list(records) + dangerous * (times - 1)


def write_training_files(config, species):
    """Writes train.jsonl and valid.jsonl for one species. Returns the folder and the row counts."""
    data_dir = pipeline.ROOT / config["data_dir"]
    out = data_dir / "training" / species
    out.mkdir(parents=True, exist_ok=True)
    settings = config["training"]
    train = repeat_danger(
        read_records(data_dir / "datasets" / species / "train.jsonl"),
        pipeline.for_species(settings["danger_repeat"], species),
        settings["danger_spread"],
    )
    val = read_records(data_dir / "datasets" / species / "val.jsonl")
    n = min(settings["validation_examples"], len(val))
    keep = set(random.Random(f"valid:{species}").sample(range(len(val)), n))
    valid = [r for i, r in enumerate(val) if i in keep]
    for name, records in (("train", train), ("valid", valid)):
        with open(out / f"{name}.jsonl", "w") as f:
            f.writelines(
                json.dumps(training_row(r, prompts.sends_picture(config))) + "\n"
                for r in records
            )
    return out, len(train), len(valid)


def check_training_rows(path, picture=False):
    """Raise if the file was written for another template (its answers are not bare labels), or
    with pictures where the config sends none, or the other way round."""
    answers = {answer(label) for label in labels.LABELS}
    for row in read_records(path):
        if (
            row["messages"][-1]["content"] not in answers
            or ("images" in row) != picture
        ):
            raise SystemExit(
                f"{path} was not written for the current prompt template and snapshot.send. "
                "Run python -m tools.microsims.training_files first."
            )


def write_if_changed(path, text):
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)


def ensure_plain_base(config):
    """Creates the base model folder with the plain template, or brings it up to date with the
    config's base model and PLAIN_TEMPLATE. Returns it."""
    source = Path(config["training"]["base_model"]).expanduser()
    target = pipeline.ROOT / config["data_dir"] / "base-plain"
    tokenizer_config = json.loads((source / "tokenizer_config.json").read_text())
    tokenizer_config["chat_template"] = PLAIN_TEMPLATE
    files = {
        file.name: file.resolve()
        for file in source.iterdir()
        if file.name not in ("tokenizer_config.json", "chat_template.jinja")
    }
    target.mkdir(parents=True, exist_ok=True)
    for link in target.iterdir():
        if link.is_symlink() and link.resolve() != files.get(link.name):
            link.unlink()  # left from another base model
    for name, file in files.items():
        if not (target / name).exists():
            (target / name).symlink_to(file)
    write_if_changed(
        target / "tokenizer_config.json", json.dumps(tokenizer_config, indent=2)
    )
    write_if_changed(target / "chat_template.jinja", PLAIN_TEMPLATE)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--species", choices=pipeline.SPECIES, action="append")
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    print(f"base model folder: {ensure_plain_base(config)}")
    for species in args.species or pipeline.SPECIES:
        out, n_train, n_valid = write_training_files(config, species)
        print(f"{species}: {n_train} training rows, {n_valid} validation rows in {out}")


if __name__ == "__main__":
    main()
