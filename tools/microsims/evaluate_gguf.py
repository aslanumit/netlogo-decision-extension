"""Measure an exported model through llama-server and compare it with its MLX original (plan Task 7).

Sends every example of a data set to the llama-server release that the extension uses, started with
the extension's flags, in the extension's request (LlamaClient.labelProbabilities), one at a time.
The MLX side is not run again: evaluate_mlx must have measured the run on the same set before.

Usage: python -m tools.microsims.evaluate_gguf --run data/micro-sims/models/sheep-decay \
           --species sheep [--set val] [--limit N] [--overwrite]

Writes <data_dir>/evaluation/<run>-gguf-<species>-<set>.jsonl and .json, as evaluate_mlx does. Exits
with an error if the gates fail: the same choice in at least 95% of the examples and a mean
probability difference of at most 0.01.
"""

import argparse
import base64
import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

from tools.microsims import (
    labels,
    offline_metrics,
    pipeline,
    prompts,
    runs,
    training_files,
)

SAME_CHOICE, MEAN_DIFFERENCE = 0.95, 0.01  # the gates of plan Task 1


def http(url, payload=None, timeout=120):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def start_server(server, gguf, projector, log):
    """llama-server with the extension's flags (ProcessServerLauncher). projector: None for a model
    that gets no pictures. Returns the process and its URL."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    process = subprocess.Popen(
        [
            *(str(server), "-m", str(gguf)),
            *(("--mmproj", str(projector)) if projector else ()),
            *("--host", "127.0.0.1", "--port", str(port), "-np", "1", "-c", "4096"),
            *("--no-webui", "-cram", "0", "-lv", "2"),
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(240):
        if process.poll() is not None:
            raise RuntimeError(f"llama-server stopped at the start, see {log.name}")
        try:
            if http(url + "/health", timeout=2).get("status") == "ok":
                return process, url
        except OSError:
            pass
        time.sleep(0.5)
    process.terminate()
    raise RuntimeError(f"llama-server did not become ready, see {log.name}")


def label_token(url, label):
    tokens = http(url + "/tokenize", {"content": " " + label})["tokens"]
    if len(tokens) != 1:
        raise ValueError(f"the label {label!r} is not one token")
    return tokens[0]


MIN_SHARED = 400  # characters; LlamaClient.MIN_SHARED_CHARS


def read_shared(url, shared):
    """Lets the server read the text that all prompts start with, as LlamaClient.readShared does.
    Returns its number of tokens."""
    request = {"prompt": shared, "n_predict": 0, "cache_prompt": True}
    timings = http(url + "/completion", request)["timings"]
    return timings["cache_n"] + timings["prompt_n"]


def label_probabilities(url, marker, ids, picture, text, shared_tokens=0):
    """The labels' probabilities, from the request that the extension sends. picture: a file, or
    None for a prompt that is only text (marker is then not used). shared_tokens: the tokens of the
    shared text if the server has read it (read_shared). An answer that did not start right after it
    raises an error here; LlamaClient reads the shared text again."""
    prompt = f"{text}\nAnswer:"
    if picture:
        prompt = {
            "prompt_string": marker + prompt,
            "multimodal_data": [base64.b64encode(Path(picture).read_bytes()).decode()],
        }
    request = {
        "prompt": prompt,
        "n_predict": 1,
        "n_probs": len(ids),
        "post_sampling_probs": True,
        "samplers": ["temperature"],
        "temperature": 1.0,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.0,
        "logit_bias": [[i, 100.0] for i in ids],
        "cache_prompt": shared_tokens > 0,
    }
    response = http(url + "/completion", request)
    if shared_tokens:
        reused = response["timings"]["cache_n"]
        if not shared_tokens - 8 <= reused <= shared_tokens:
            raise RuntimeError(f"{reused} tokens reused, {shared_tokens} are shared")
    top = {
        e["id"]: e["prob"] for e in response["completion_probabilities"][0]["top_probs"]
    }
    p = [top[i] for i in ids]
    return [x / sum(p) for x in p]


def parity(original, exported):
    """How far the exported model's label probabilities are from the original's."""
    a, b = np.array(original), np.array(exported)
    same = a.argmax(1) == b.argmax(1)
    top = np.sort(a, axis=1)
    margins = (top[:, -1] - top[:, -2])[~same]
    return {
        "examples": len(a),
        "same_choice": float(same.mean()),
        "mean_difference": float(np.abs(a - b).mean()),
        "largest_difference": float(np.abs(a - b).max()),
        # how decided the original was where the two choose differently
        "largest_margin_where_different": float(margins.max()) if len(margins) else 0.0,
        "passed": bool(
            same.mean() >= SAME_CHOICE and np.abs(a - b).mean() <= MEAN_DIFFERENCE
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--species", required=True, choices=pipeline.SPECIES)
    ap.add_argument("--set", default="val", dest="set_name")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    data = pipeline.ROOT / config["data_dir"]
    problem = runs.prompt_mismatch(args.run, config)
    if problem:
        raise SystemExit(problem)
    records = training_files.read_records(
        data / "datasets" / args.species / f"{args.set_name}.jsonl"
    )[: args.limit]
    suffix = f"{args.species}-{args.set_name}"
    reference = training_files.read_records(
        data / "evaluation" / f"{args.run.name}-{suffix}.jsonl"
    )[: args.limit]
    if [r["id"] for r in records] != [r["id"] for r in reference]:
        raise SystemExit("the MLX results are not for the examples of this data set")
    name = f"{args.run.name}-gguf" + (f"-first{args.limit}" if args.limit else "")
    stem = data / "evaluation" / f"{name}-{suffix}"
    runs.check_new_output(stem, args.overwrite)

    export = json.loads((args.run / "export.json").read_text())
    expand = lambda key: Path(config["export"][key]).expanduser()
    send_picture = prompts.sends_picture(config)
    projector = expand("projector") if send_picture else None
    probabilities, seconds = [], []
    with open(f"{stem}.log", "w") as log:
        process, url = start_server(expand("server"), export["gguf"], projector, log)
        try:
            marker = http(url + "/props")["media_marker"] if send_picture else None
            ids = [label_token(url, label) for label in labels.LABELS]
            shared = prompts.shared_rules(records[0]["text"], config, args.species)
            if send_picture or len(shared) < MIN_SHARED:
                shared = ""  # the picture comes first, or there is too little to share
            shared_tokens = read_shared(url, shared) if shared else 0
            for r in records:
                picture = r["picture"] if send_picture else None
                ask = (url, marker, ids, picture, r["text"], shared_tokens)
                t0 = time.perf_counter()
                try:
                    p = label_probabilities(*ask)
                except RuntimeError:  # for example the same prompt twice in a row
                    read_shared(url, shared)
                    p = label_probabilities(*ask)
                probabilities.append(p)
                seconds.append(time.perf_counter() - t0)
        finally:
            process.terminate()
            process.wait(timeout=30)
    with open(f"{stem}.jsonl", "w") as f:
        for r, p in zip(records, probabilities, strict=True):
            f.write(json.dumps({"id": r["id"], "probabilities": p}) + "\n")
    summary = offline_metrics.summarize(records, probabilities)
    comparison = parity([r["probabilities"] for r in reference], probabilities)
    summary["seconds_per_example"] = float(np.median(seconds))
    summary["parity"] = comparison
    with open(f"{stem}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        "\n".join(
            offline_metrics.markdown(
                [(f"{name}, {suffix.replace('-', ', ')}", summary)]
            )
        )
    )
    print(json.dumps(comparison, indent=2))
    print(
        f"request: median {1000 * np.median(seconds):.0f} ms,"
        f" 95th percentile {1000 * np.percentile(seconds, 95):.0f} ms"
    )
    if not comparison["passed"]:
        raise SystemExit("the gates failed")


if __name__ == "__main__":
    main()
