"""Run a model in MLX on a data set and measure it against the teacher (plan Task 6 Step 6).

Runs in the training env (mlx-vlm). The prompt is the one the decision extension sends: the
vision block if the config's snapshot.send is on, the text, a newline and "Answer:". The label
probabilities are the softmax of the three label tokens' logits at the next position, as the
extension's readout gives them.

Usage: <training python> -m tools.microsims.evaluate_mlx --species sheep --set val \
           [--adapter <run folder> [--checkpoint STEP]] [--name NAME] [--limit N]
           [--overwrite] [--allow-prompt-mismatch]

Writes <data_dir>/evaluation/<name>-<species>-<set>.jsonl (id and probabilities per example) and
a .json summary next to it. For sheep it also prints the simple rules of baselines.py on the same
examples. Without --adapter the untrained base model is measured. The default
name is "base", the run folder's name, or "<run>-step<STEP>". Existing results are not replaced
without --overwrite. --checkpoint measures the weights the trainer saved at that step, also
while the run is still going: this is how a run is judged early.

A model is measured only on prompts built the way its training prompts were: the run folder's
run.json must match the current config's prompt settings (runs.py), unless
--allow-prompt-mismatch is given.
"""

import argparse
import json
import time

from tools.microsims import (
    baselines,
    labels,
    offline_metrics,
    pipeline,
    prompts,
    runs,
    training_files,
)

# MLX keeps freed memory for reuse, by default nearly as much as the machine has. Prompts of many
# lengths fill that up, and next to a running training (about 28 GB) the machine then swaps.
CACHE_LIMIT = 512 * 2**20

VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"


def label_probabilities(model, processor, image_token, label_ids, picture, text):
    """The model's probabilities of the three labels after the extension's prompt. picture: a file,
    or None for a prompt that is only text."""
    import mlx.core as mx
    import numpy as np
    from mlx_vlm.utils import prepare_inputs

    inputs = prepare_inputs(
        processor,
        images=[picture] if picture else None,
        prompts=[(VISION_BLOCK if picture else "") + text + "\nAnswer:"],
        image_token_index=image_token,
    )
    extra = {
        k: v
        for k, v in inputs.items()
        if k not in ("input_ids", "pixel_values", "attention_mask")
    }
    out = model(
        inputs["input_ids"],
        inputs.get("pixel_values"),
        mask=inputs.get("attention_mask"),
        **extra,
    )
    logits = getattr(out, "logits", out)[0, -1, :]
    lab = np.array(logits[mx.array(label_ids)].astype(mx.float32), dtype=np.float64)
    p = np.exp(lab - lab.max())
    return [float(x) for x in p / p.sum()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--species", required=True, choices=pipeline.SPECIES)
    ap.add_argument("--set", default="val", dest="set_name")
    ap.add_argument("--adapter")
    ap.add_argument("--checkpoint", type=int)
    ap.add_argument("--name")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--allow-prompt-mismatch", action="store_true")
    args = ap.parse_args()

    config = pipeline.load_config(args.config)
    data_dir = pipeline.ROOT / config["data_dir"]
    weights = None
    if args.adapter:
        weights = runs.adapter_file(args.adapter, args.checkpoint)
        problem = runs.prompt_mismatch(args.adapter, config)
        if problem and not args.allow_prompt_mismatch:
            raise SystemExit(
                f"{problem}. Pass --allow-prompt-mismatch to measure it anyway."
            )
    elif args.checkpoint is not None:
        raise SystemExit("--checkpoint needs --adapter")
    name = args.name or runs.evaluation_name(args.adapter, args.checkpoint)
    out = data_dir / "evaluation"
    stem = out / f"{name}-{args.species}-{args.set_name}"
    runs.check_new_output(stem, args.overwrite)

    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.utils import load_config

    mx.set_cache_limit(CACHE_LIMIT)
    records = training_files.read_records(
        data_dir / "datasets" / args.species / f"{args.set_name}.jsonl"
    )
    if args.limit:
        records = records[: args.limit]
    base = str(data_dir / "base-plain")
    model, processor = load(base, adapter_path=str(weights) if weights else None)
    model_config = load_config(base)
    image_token = model_config.get("image_token_index") or model_config.get(
        "image_token_id"
    )
    tok = processor.tokenizer
    label_ids = []
    for word in labels.LABELS:
        ids = tok.encode(" " + word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"the label {word!r} is not one token")
        label_ids.append(ids[0])

    out.mkdir(parents=True, exist_ok=True)
    send_picture = prompts.sends_picture(config)
    probabilities = []
    t0 = time.perf_counter()
    with open(f"{stem}.jsonl", "w") as f:
        for r in records:
            p = label_probabilities(
                model,
                processor,
                image_token,
                label_ids,
                r["picture"] if send_picture else None,
                r["text"],
            )
            probabilities.append(p)
            f.write(json.dumps({"id": r["id"], "probabilities": p}) + "\n")
    seconds = time.perf_counter() - t0
    summary = offline_metrics.summarize(records, probabilities)
    summary["seconds_per_example"] = seconds / len(records)
    with open(f"{stem}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        "\n".join(
            offline_metrics.markdown(
                [(f"{name}, {args.species}, {args.set_name}", summary)]
            )
        )
    )
    if args.species == "sheep" and all(map(baselines.has_text_view, records)):
        rows = [(name, summary), *baselines.summaries(records)]
        print("\nAgainst rules without a model, on the same examples (baselines.py):\n")
        print("\n".join(baselines.markdown(rows)))
    print(
        f"{len(records)} examples, {1000 * seconds / len(records):.0f} ms each,"
        f" peak MLX memory {mx.get_peak_memory() / 1e9:.1f} GB"
    )


if __name__ == "__main__":
    main()
