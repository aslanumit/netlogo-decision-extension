"""Measure Google's decision model on sheep states (plan Task 9). It sends the prompts to Google.

Usage: python -m tools.microsims.evaluate_gemini [--model gemini-decision-2] [--set val] [--every 20]
           [--parallel 1]

Every state is one request to the Decisions API (https://aistudio.google.com/docs/decisions-api): the
prompt of our sheep model as the input, and one choice question with the options left, straight and
right. The answer holds a probability per option. Nothing but the prompt is sent.

The key comes from the environment variable GEMINI_API_KEY or, if that is not set, from the macOS
keychain (service "gemini-api-key"). It is never printed or written to a file. Use a key of a paid
project: Google uses the requests of the free tier to improve its products.

Writes <data_dir>/evaluation/<model>[-every<N>]-sheep-<set>.jsonl and .json; existing results are not
replaced. Answers are kept as they come in, so a run that stops can be repeated without asking again.
"""

import argparse
import json
import os
import statistics
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from tools.microsims import (
    baselines,
    labels,
    offline_metrics,
    pipeline,
    runs,
    training_files,
)

URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
KEYCHAIN_SERVICE = "gemini-api-key"
DOLLARS_PER_TOKEN = 0.10 / 1e6  # input tokens, paid tier; there are no output tokens
QUESTION = "Which way do you go: left, straight or right?"
WAIT = (1, 4, 15, 60)  # seconds before asking again after a limit or a server error


def api_key():
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        found = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:  # not macOS
        found = None
    if found is None or found.returncode or not found.stdout.strip():
        raise SystemExit(
            "no key: set GEMINI_API_KEY in this session, or store it in the keychain"
        )
    return found.stdout.strip()


def request_of(model, text):
    """The body of one request. The options need no description: the text explains the moves."""
    return {
        "model": model,
        "input": text,
        "questions": {
            "move": {
                "type": "choice",
                "instructions": QUESTION,
                "criteria": dict.fromkeys(labels.LABELS, ""),
            }
        },
    }


def probabilities_of(response):
    """The options' probabilities in the order of LABELS, and the number of input tokens."""
    given = response["answers"]["move"]["probabilities"]
    p = [float(given[x]) for x in labels.LABELS]
    if min(p) < 0 or not 0.98 <= sum(p) <= 1.02:
        raise ValueError(f"these are no probabilities: {given}")
    return [x / sum(p) for x in p], int(response["usage"]["total_input_tokens"])


def ask(key, model, text):
    """(probabilities, input tokens, seconds of the request that was answered)"""
    body = json.dumps(request_of(model, text)).encode()
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}
    for wait in (*WAIT, None):
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(
                urllib.request.Request(URL, data=body, headers=headers), timeout=60
            ) as response:
                answer = json.loads(response.read())
            return *probabilities_of(answer), time.perf_counter() - start
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if wait is None or (e.code != 429 and e.code < 500):
                raise SystemExit(f"HTTP {e.code} from Google: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            if wait is None:
                raise SystemExit(f"no answer from Google: {e}") from None
        time.sleep(wait)
    raise AssertionError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--model", default="gemini-decision-2")
    ap.add_argument("--set", default="val", dest="set_name")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--parallel", type=int, default=1, help="requests at the same time")
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    data = pipeline.ROOT / config["data_dir"]
    records = training_files.read_records(
        data / "datasets/sheep" / f"{args.set_name}.jsonl"
    )[:: args.every]
    name = args.model + (f"-every{args.every}" if args.every > 1 else "")
    stem = data / "evaluation" / f"{name}-sheep-{args.set_name}"
    runs.check_new_output(stem, False)
    partial = stem.with_name(f"{stem.name}.partial")
    done = {}
    if partial.exists():
        done = {r["id"]: r for r in training_files.read_records(partial)}
    key = api_key()
    missing = [r for r in records if r["id"] not in done]

    def answer(record):
        p, tokens, seconds = ask(key, args.model, record["text"])
        return {
            "id": record["id"], "probabilities": p, "tokens": tokens, "seconds": seconds,
        }  # fmt: skip

    with open(partial, "a") as f, ThreadPoolExecutor(args.parallel) as pool:
        for row in pool.map(answer, missing):
            done[row["id"]] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
    rows = [done[r["id"]] for r in records]
    with open(f"{stem}.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in rows)
    tokens = sum(x["tokens"] for x in rows)
    summary = offline_metrics.summarize(records, [x["probabilities"] for x in rows])
    summary |= {
        "model": args.model,
        "question": QUESTION,
        "asked_on": time.strftime("%Y-%m-%d"),
        "input_tokens": tokens,
        "dollars": tokens * DOLLARS_PER_TOKEN,
        "parallel": args.parallel,
        "seconds_per_example": statistics.median(x["seconds"] for x in rows),
    }
    with open(f"{stem}.json", "w") as f:
        json.dump(summary, f, indent=2)
    partial.unlink()
    print(
        "\n".join(baselines.markdown([(name, summary), *baselines.summaries(records)]))
    )
    print(
        f"{len(rows)} states, {tokens / len(rows):.0f} input tokens each,"
        f" {summary['dollars']:.4f} dollars in all,"
        f" {1000 * summary['seconds_per_example']:.0f} ms per request (median)"
    )


if __name__ == "__main__":
    main()
