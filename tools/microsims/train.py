"""Train one species' model with mlx-vlm's stock trainer, with the settings of the config.

Usage: <decision-tools python> -m tools.microsims.train --species sheep --name NAME [--iters N]
           [--seed N]

Run it with the python of the env decision-tools, called directly (conda run holds the output
back); it starts the trainer with the config's training.python (env decision-train).

Writes <data_dir>/models/<name>/: run.json (what the model is trained on, see runs.py),
command.txt, train.log, progress.jsonl, the adapter weights and a checkpoint every 500 steps.
Every run starts from the base model and gets a folder of its own: a folder that already holds a
run is refused. --iters overrides the number of steps (for a timing run), --seed the config's seed
(to repeat a run: other starting values of the adapters, another order of the batches). run.json
records the seed that was used.
"""

import argparse
import math
import shlex
import subprocess

from tools.microsims import pipeline, prompts, runs, training_files


def train_command(config, species, out_dir, iters=None):
    """The trainer's command line for one species."""
    t = config["training"]
    data = pipeline.ROOT / config["data_dir"] / "training" / species
    with open(data / "train.jsonl") as f:
        examples = sum(1 for _ in f)
    steps = iters or math.ceil(examples * t["epochs"] / t["batch_size"])
    base = pipeline.ROOT / config["data_dir"] / "base-plain"
    schedule = []
    if t.get("lr_schedule", "constant") != "constant":
        schedule = [
            "--lr-schedule", t["lr_schedule"], "--min-learning-rate", str(t["min_learning_rate"]),
        ]  # fmt: skip
    return [
        t["python"], "-m", "mlx_vlm.train",
        "--model", str(base), "--data", str(data),
        "--train-split", "train", "--validation-split", "valid", "--train-on-completions",
        "--batch-size", str(t["batch_size"]), "--iters", str(steps),
        "--lora-rank", str(t["lora_rank"]), "--lora-alpha", str(t["lora_alpha"]),
        "--learning-rate", str(t["learning_rate"]), "--seed", str(t["seed"]),
        "--bias-correction" if t["bias_correction"] else "--no-bias-correction", *schedule,
        "--steps-per-report", str(min(50, steps)), "--steps-per-eval", str(t["steps_per_eval"]),
        "--val-batches", "-1", "--steps-per-save", "500",
        "--adapter-file", str(out_dir / "weights.safetensors"),
        "--progress-file", str(out_dir / "progress.jsonl"),
    ]  # fmt: skip


def with_seed(config, seed):
    """The config with another training seed, or unchanged if seed is None."""
    if seed is None:
        return config
    return config | {"training": config["training"] | {"seed": seed}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--species", required=True, choices=pipeline.SPECIES)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--seed", type=int, help="instead of the config's training.seed")
    ap.add_argument("--name", required=True, help="the run's folder under models/")
    args = ap.parse_args()
    config = with_seed(pipeline.load_config(args.config), args.seed)
    training_files.ensure_plain_base(config)
    data_dir = pipeline.ROOT / config["data_dir"]
    for name in ("train.jsonl", "valid.jsonl"):
        training_files.check_training_rows(
            data_dir / "training" / args.species / name, prompts.sends_picture(config)
        )
    out_dir = data_dir / "models" / args.name
    runs.check_new_run_folder(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = train_command(config, args.species, out_dir, args.iters)
    runs.write_run_record(
        out_dir,
        runs.run_record(
            config, args.species, data_dir / "training" / args.species, shlex.join(cmd)
        ),
    )
    (out_dir / "command.txt").write_text(shlex.join(cmd) + "\n")
    with open(out_dir / "train.log", "w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"trained: {out_dir}")


if __name__ == "__main__":
    main()
