"""Does a decision model get obvious choices right? The check for the extension's list of models.

Usage: python tools/obvious_choices.py <model.gguf> [llama-server arguments, e.g. -b 4096 -ub 4096]

It starts the extension's llama-server with the model and asks it what the extension would ask, in made-up
situations whose answer nobody doubts, 20 of each kind. Every option is the right one equally often, so a model
that always picks the same option gets the "chance" value. It shows whether a model understands such texts at all, not
how good it is. Two wordings of the same sheep are used: a list, as in demo/Wolf Sheep Decision, and sentences.
"""

import argparse
import json
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SERVER = "llama.cpp/b11960"
PORT = 18923
N = 20
SIDES = ["up", "right", "down", "left"]
SHEEP = (
    "You are a sheep in a wolf-sheep predation model. You gain energy by eating green grass, moving costs "
    "energy, and you die when your energy runs out. Wolves eat sheep. Each step you move one patch up, right, "
    "down or left. Pick the best heading."
)
DRIVER = (
    "You drive a car on a one-lane road with a speed limit of 50. Drive as fast as allowed, but never hit "
    "the car ahead. What do you do now?"
)
WORKER = (
    "People who feel ill stay home. All others go to work. What does this person do?"
)
TRADER = "A trader buys below a price of 50, sells above a price of 100, and waits in between. What does the trader do?"


def seen_list(grass, wolves, energy):
    """The state text of demo/Wolf Sheep Decision."""
    lines = [f"energy: {energy}"]
    for side in SIDES:
        g, w = grass.get(side), wolves.get(side)
        lines.append(
            f"{side}: nearest grass {g or 'none'}, grass count {2 if g else 0}, "
            f"nearest wolf {w or 'none'}, wolf count {1 if w else 0}"
        )
    return "\n".join([*lines, "Choose: up, right, down or left."])


def seen_sentences(grass, wolves, energy):
    where = {
        "up": "above you",
        "right": "to your right",
        "down": "below you",
        "left": "to your left",
    }
    text = [f"Your energy is {energy}."]
    text += [f"There is grass {where[s]}, {d} patches away." for s, d in grass.items()]
    text += [
        f"There is a wolf {where[s]}, {d} patches away." for s, d in wolves.items()
    ]
    return " ".join(text)


def situations(seed=1):
    """kind -> list of (question, state, options, right answers)."""
    rng = random.Random(seed)
    out = {}
    for name, seen in (("list", seen_list), ("sentences", seen_sentences)):
        grass, flee, safe = [], [], []
        for i in range(N):
            a, b = SIDES[i % 4], SIDES[(i + 1 + i // 4 % 3) % 4]
            energy, near = rng.randint(3, 30), rng.randint(1, 3)
            grass.append((SHEEP, seen({a: near}, {}, energy), SIDES, {a}))
            flee.append((SHEEP, seen({}, {a: 1}, energy), SIDES, set(SIDES) - {a}))
            safe.append((SHEEP, seen({a: 1, b: 1}, {b: 1}, energy), SIDES, {a}))
        out |= {
            f"grass ({name})": grass,
            f"away from wolf ({name})": flee,
            f"grass without wolf ({name})": safe,
        }
    actions = ["speed up", "keep the speed", "brake"]
    drive = []
    for i in range(N):
        case, gap = i % 3, rng.randint(3, 8)
        drive.append(
            [
                (
                    f"Your speed is {rng.randint(10, 30)}. The road ahead is empty.",
                    "speed up",
                ),
                ("Your speed is 50. The road ahead is empty.", "keep the speed"),
                (
                    f"Your speed is 50. A car stands still {gap} meters ahead of you.",
                    "brake",
                ),
            ][case]
        )
    out["driving"] = [(DRIVER, s, actions, {a}) for s, a in drive]
    feel = [
        ("This person has a fever and feels ill.", "stay home"),
        ("This person feels well.", "go to work"),
        ("This person does not feel well.", "stay home"),
        ("This person does not feel ill.", "go to work"),
    ]
    out["following a rule"] = [
        (WORKER, feel[i % 4][0], ["stay home", "go to work"], {feel[i % 4][1]})
        for i in range(N)
    ]
    trade = []
    for i in range(N):
        price, act = [
            (rng.randint(5, 45), "buy"),
            (rng.randint(105, 300), "sell"),
            (rng.randint(55, 95), "wait"),
        ][i % 3]
        trade.append((TRADER, f"price: {price}", ["buy", "sell", "wait"], {act}))
    out["comparing numbers"] = trade
    return out


def chance(cases):
    """Expected number right of a model that picks at random."""
    return sum(len(right) / len(options) for _, _, options, right in cases)


def ask(port, question, state, options):
    """The extension's request (LlamaClient.choiceProbabilities); the most probable option."""
    criteria = {o: None for o in options}
    pick = {"type": "choice", "instructions": question, "criteria": criteria}
    body = json.dumps({"state": state, "questions": {"pick": pick}}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/systemone",
        body,
        {"content-type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        p = json.load(response)["answers"]["pick"]["probabilities"]
    return max(options, key=lambda o: p[o])


def wait_until_ready(server, port, seconds=120):
    for _ in range(seconds * 4):
        if server.poll() is not None:
            sys.exit("llama-server stopped while loading the model")
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=1
            ) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.25)
    sys.exit("llama-server is not ready")


def start(model, port, extra=(), binary=None):
    """A running llama-server (the extension's, unless `binary` is given) that has loaded `model`."""
    if binary is None:
        folder = Path.home() / ".netlogo-decision" / SERVER
        binary = next(p for p in folder.rglob("llama-server") if p.is_file())
    flags = f"-np 1 -c 4096 --no-webui -cram 0 --port {port}".split()
    server = subprocess.Popen(
        [binary, "-m", model, *flags, *extra],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wait_until_ready(server, port)
    return server


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument(
        "--server", type=Path, help="another llama-server than the extension's"
    )
    args, extra = ap.parse_known_args()
    server = start(args.model, args.port, extra, args.server)
    try:
        cases, right, began = situations(), {}, time.time()
        for kind, group in cases.items():
            right[kind] = sum(ask(args.port, q, s, o) in r for q, s, o, r in group)
        ms = 1000 * (time.time() - began) / sum(map(len, cases.values()))
    finally:
        server.terminate()
        server.wait()
    print(
        f"{args.model.name}: {sum(right.values())} of {sum(map(len, cases.values()))}, {ms:.0f} ms per decision"
    )
    for kind, n in right.items():
        print(
            f"  {kind:32s} {n:3d} of {len(cases[kind])}   chance {chance(cases[kind]):.0f}"
        )


if __name__ == "__main__":
    main()
