"""Measure a larger model without training on sheep states (plan Task 9b), with MLX on this machine.

Usage: <training python> -m tools.microsims.evaluate_larger --model mlx-community/gemma-4-12B-it-qat-4bit \
           --name gemma-12b --mode readout|word|think [--set val] [--every 20] [--max-tokens 1500]

The model gets the prompt of our sheep model (rules and text view) and one more line that asks for a
one-word answer, in its own chat format. Modes:
  readout  the probabilities of the three labels as its first word, from one pass over the prompt
  word     it writes its answer; the first label in it counts
  think    its thinking mode: it writes its reasoning first, at most --max-tokens tokens in all

--every N takes every Nth state of the set (a pilot). An answer without a label counts as a random
choice and is reported. Writes <data_dir>/evaluation/<name>-<mode>[-every<N>]-sheep-<set>.jsonl (id,
probabilities; for written answers also the text) and .json; existing results are not replaced.
"""

import argparse
import json
import re
import statistics
import time

from tools.microsims import (
    baselines,
    labels,
    offline_metrics,
    pipeline,
    runs,
    training_files,
)

ASK = "Answer with one word only: left, straight or right."
END_OF_THOUGHT = "<channel|>"


def answered(text, thinking=False):
    """The label that a written answer gives, or None. After thinking, only what follows the thoughts
    counts; an answer that is still thinking when it is cut off gives none."""
    if thinking:
        _, end, text = text.rpartition(END_OF_THOUGHT)
        if not end:
            return None
    found = re.search(rf"\b({'|'.join(labels.LABELS)})\b", text.lower())
    return found[1] if found else None


def as_probabilities(label):
    if label is None:
        return [1 / len(labels.LABELS)] * len(labels.LABELS)
    return [float(x == label) for x in labels.LABELS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mode", required=True, choices=("readout", "word", "think"))
    ap.add_argument("--set", default="val", dest="set_name")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=1500)
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    data = pipeline.ROOT / config["data_dir"]
    records = training_files.read_records(
        data / "datasets/sheep" / f"{args.set_name}.jsonl"
    )[:: args.every]
    name = f"{args.name}-{args.mode}" + (
        f"-every{args.every}" if args.every > 1 else ""
    )
    stem = data / "evaluation" / f"{name}-sheep-{args.set_name}"
    runs.check_new_output(stem, False)

    import mlx.core as mx
    import numpy as np
    from mlx_vlm import generate, load

    mx.set_cache_limit(2 * 2**30)
    model, processor = load(args.model)
    tokenizer = getattr(processor, "tokenizer", processor)
    ids = [tokenizer.encode(x, add_special_tokens=False) for x in labels.LABELS]
    if any(len(x) != 1 for x in ids):
        raise SystemExit("a label is not one token for this model")
    first = mx.array([x[0] for x in ids])

    def prompt_of(record):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{record['text']}\n{ASK}"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.mode == "think",
        )

    rows, seconds, written, missing = [], [], [], 0
    for r in records:
        prompt = prompt_of(r)
        start = time.perf_counter()
        if args.mode == "readout":
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            out = model(mx.array([tokens]))
            logits = getattr(out, "logits", out)[0, -1, :].astype(mx.float32)
            chosen = np.array(logits[first], dtype=np.float64)
            everything = float(mx.logsumexp(logits))
            p = np.exp(chosen - chosen.max())
            share = float(np.exp(chosen - everything).sum())
            row = {"probabilities": (p / p.sum()).tolist(), "label_share": share}
        else:
            out = generate(
                model, processor, prompt, verbose=False, temperature=0.0,
                max_tokens=args.max_tokens if args.mode == "think" else 8,
            )  # fmt: skip
            text = getattr(out, "text", out)
            label = answered(text, args.mode == "think")
            missing += label is None
            written.append(getattr(out, "generation_tokens", 0))
            row = {"probabilities": as_probabilities(label), "text": text}
        seconds.append(time.perf_counter() - start)
        rows.append({"id": r["id"]} | row)
    with open(f"{stem}.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    summary = offline_metrics.summarize(records, [x["probabilities"] for x in rows])
    summary |= {
        "model": args.model,
        "ask": ASK,
        "without_a_label": missing,
        "seconds_per_example": statistics.median(seconds),
        "tokens_written": statistics.fmean(written) if written else 0,
        "peak_gb": mx.get_peak_memory() / 1e9,
    }
    with open(f"{stem}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        "\n".join(baselines.markdown([(name, summary), *baselines.summaries(records)]))
    )
    share = [x["label_share"] for x in rows if "label_share" in x]
    print(
        f"{len(records)} states, {1000 * summary['seconds_per_example']:.0f} ms each (median),"
        f" {summary['tokens_written']:.0f} tokens written, {missing} without a label,"
        f" peak {summary['peak_gb']:.1f} GB"
        + (
            f", the labels hold {statistics.fmean(share):.0%} of the first word"
            if share
            else ""
        )
    )


if __name__ == "__main__":
    main()
