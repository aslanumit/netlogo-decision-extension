"""Ask an open decision model about the sheep's states, without training and as the extension would ask it.

Usage: python -m tools.microsims.evaluate_decision <model.gguf> --name d1-2b [--set val] [--every 20] \
           [llama-server arguments, e.g. -b 4096 -ub 4096]

The rules of the world are the question (decision:context) and the rest of the prompt is the state
(decision:describe-state), as the NetLogo model's `describe-self` splits them. The request is the extension's
(`LlamaClient.choiceProbabilities`), sent to its llama-server. Writes <data_dir>/evaluation/<name>[-every<N>]-sheep-
<set>.jsonl and .json; existing results are not replaced.
"""

import argparse
import json
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

from tools import obvious_choices
from tools.microsims import (
    baselines,
    labels,
    offline_metrics,
    pipeline,
    prompts,
    runs,
    training_files,
)

PORT = 18941


def split(text, config):
    """(question, state): the part that all sheep share, and the rest."""
    shared = prompts.shared_rules(text, config, "sheep")
    return shared.rstrip("\n"), text[len(shared) :]


def ask(port, question, state):
    body = json.dumps(
        {
            "state": state,
            "questions": {
                "pick": {
                    "type": "choice",
                    "instructions": question,
                    "criteria": dict.fromkeys(labels.LABELS),
                }
            },
        }
    ).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/systemone",
        body,
        {"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        given = json.load(response)["answers"]["pick"]["probabilities"]
    p = [float(given[x]) for x in labels.LABELS]
    return [x / sum(p) for x in p]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("model", type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", default="val", dest="set_name")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--port", type=int, default=PORT)
    args, extra = ap.parse_known_args()
    config = pipeline.load_config(args.config)
    data = pipeline.ROOT / config["data_dir"]
    records = training_files.read_records(
        data / "datasets/sheep" / f"{args.set_name}.jsonl"
    )[:: args.every]
    name = args.name + (f"-every{args.every}" if args.every > 1 else "")
    stem = data / "evaluation" / f"{name}-sheep-{args.set_name}"
    runs.check_new_output(stem, False)
    server = obvious_choices.start(args.model, args.port, extra)
    rows = []
    try:
        for r in records:
            start = time.perf_counter()
            p = ask(args.port, *split(r["text"], config))
            seconds = time.perf_counter() - start
            rows.append({"id": r["id"], "probabilities": p, "seconds": seconds})
    finally:
        server.terminate()
        server.wait(timeout=10)
    with open(f"{stem}.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    given = [x["probabilities"] for x in rows]
    summary = offline_metrics.summarize(records, given) | {
        "model": args.model.name,
        "arguments": extra,
        "calibration": offline_metrics.calibration(records, given),
        "seconds_per_example": statistics.median(x["seconds"] for x in rows),
    }
    with open(f"{stem}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        "\n".join(baselines.markdown([(name, summary), *baselines.summaries(records)]))
    )
    print(
        f"{len(rows)} states, {1000 * summary['seconds_per_example']:.0f} ms per request (median)"
    )


if __name__ == "__main__":
    try:
        main()
    except subprocess.TimeoutExpired:
        raise SystemExit("llama-server did not stop") from None
