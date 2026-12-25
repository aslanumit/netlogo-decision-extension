"""The teacher outside NetLogo: the cognitive model's rollouts in C, from the stored rows.

A collected row's `view` column holds what the model gives the cognitive model, so the rollouts can
be repeated later, with many more of them than NetLogo can run while it collects. teacher.c does
one state; this module compiles it (with the system's C compiler, into <data_dir>/build/), prepares
the states and checks the result against the rollout rewards that NetLogo wrote into the same rows.

Usage: python -m tools.microsims.teacher --set val [--species sheep] [--rollouts 100000]
           [--fixture FILE --states 60]

It prints the check. With --fixture it also writes some states with NetLogo's results to a file:
tools/tests/data/teacher_reference.json, which the tests compare against, was made that way.
"""

import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tools.microsims import labels, pipeline

SOURCE = Path(__file__).with_name("teacher.c")
FLAGS = ("-O3", "-std=c11", "-fPIC", "-shared")
ERRORS = {1: "too many animals", 2: "an animal left the grid"}
REACH = 14  # as in teacher.c
BARE, GRASS, UNKNOWN = 0, 1, 2
WOLF, SHEEP = 0, 1

# Rule values that the cognitive model gets from the main model's sliders (their defaults, which
# every collection has used; the tests compare them with the model file) or sets itself.
SHEEP_GAIN = 5  # sheep-gain-from-food
WOLF_GAIN = 0.7  # wolf-gain-from-food
OTHERS_ENERGY = 50  # setup-wolves and setup-sheep of the cognitive model


def compiler():
    return os.environ.get("CC") or shutil.which("cc")


def build(folder):
    """The compiled teacher in `folder`, built if this source was not compiled there before."""
    digest = hashlib.sha256(SOURCE.read_bytes() + " ".join(FLAGS).encode()).hexdigest()
    target = Path(folder) / f"teacher-{digest[:16]}.{sys.platform}.so"
    if not target.is_file():
        cc = compiler()
        if cc is None:
            raise RuntimeError("the offline teacher needs a C compiler (cc)")
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(f".{os.getpid()}.part")
        subprocess.run([cc, *FLAGS, "-o", str(part), str(SOURCE), "-lm"], check=True)
        part.replace(target)
    return target


class Teacher:
    """The compiled rollouts with the config's length, discount and death penalty."""

    def __init__(self, config):
        teacher, self.penalty = config["teacher"], config["world"]["death_penalty"]
        self.length, self.discount = teacher["length"], teacher["discount"]
        vision = config["world"]["vision"]
        # The cognitive model's world ends 2 * vision patches away and animals there are removed;
        # teacher.c leaves that out, so nobody may get that far. A visible patch's centre is at
        # most `vision` from the animal, which is up to 0.71 from the centre of its own patch.
        if vision + 2 * 0.71 + self.length >= min(2 * vision - 0.5, REACH):
            raise ValueError(
                f"rollouts of length {self.length} reach the edge of the cognitive model's world"
            )
        folder = pipeline.ROOT / config["data_dir"] / "build"
        self.function = ctypes.CDLL(str(build(folder))).teacher
        double, pointer = ctypes.c_double, ctypes.c_void_p
        self.function.restype = ctypes.c_int
        self.function.argtypes = [
            ctypes.c_int, pointer, pointer, double, double, double, double, double, ctypes.c_int,
            double, double, ctypes.c_long, ctypes.c_uint64, pointer,
        ]  # fmt: skip

    def solve(self, state, rollouts, seed):
        """Mean reward, its standard error and the share of deaths per first action."""
        others = [(*w, WOLF) for w in state["wolves"]]
        others += [(*s, SHEEP) for s in state["sheep"]]
        own = (*state["offset"], state["heading"], SHEEP if state["is_sheep"] else WOLF)
        animals = np.array([own, *others], dtype=np.float64)
        ground = np.full((2 * REACH + 1, 2 * REACH + 1), UNKNOWN, dtype=np.int8)
        for name, value in (("bare", BARE), ("grass", GRASS)):
            for x, y in state[name]:
                ground[int(y) + REACH, int(x) + REACH] = value
        grass, seen = len(state["grass"]), len(state["grass"]) + len(state["bare"])
        out = np.zeros((3, 3))
        status = self.function(
            len(animals), animals.ctypes.data, ground.ctypes.data, state["energy"], OTHERS_ENERGY,
            grass / seen if grass else 0.5, SHEEP_GAIN, WOLF_GAIN, self.length, self.discount,
            self.penalty, rollouts, seed, out.ctypes.data,
        )  # fmt: skip
        if status:
            raise ValueError(ERRORS.get(status, f"teacher.c returned {status}"))
        return {
            "q": out[:, 0].tolist(),
            "standard_error": np.sqrt(out[:, 1] / rollouts).tolist(),
            "death_share": out[:, 2].tolist(),
        }


def state_of(row):
    """What the cognitive model starts from, out of a collected row.

    The view column rounds positions to 3 decimals. The animal's own position is also in the row
    in full, so its place within its patch is taken from there.
    """
    if row.get("view") is None:
        raise ValueError(f"example {row['id']} was collected without the view column")
    view = row["view"]
    x, y = float(row["xcor"]), float(row["ycor"])
    return {
        "is_sheep": row["species"] == "sheep",
        "offset": [x - math.floor(x + 0.5), y - math.floor(y + 0.5)],
        "heading": float(row["heading"]),
        "energy": float(row["energy"]),
        **{name: view[name] for name in ("wolves", "sheep", "grass", "bare")},
    }


def seed_for(seed, example_id):
    """A 64-bit seed that depends only on the seed and the example."""
    digest = hashlib.sha256(f"teacher:{seed}:{example_id}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def solve_rows(rows, config, rollouts, seed=0):
    """Teacher.solve for every row, in order. The result does not depend on the thread count."""
    teacher = Teacher(config)
    with ThreadPoolExecutor(config.get("threads", 4)) as pool:
        return list(
            pool.map(
                lambda r: teacher.solve(state_of(r), rollouts, seed_for(seed, r["id"])),
                rows,
            )
        )


def netlogo_result(row, config):
    """The same measures from the rollout rewards that NetLogo wrote into the row."""
    rewards = [row[c] for c in pipeline.REWARD_COLUMNS]
    teacher, penalty = config["teacher"], config["world"]["death_penalty"]
    return {
        "rollouts": min(len(r) for r in rewards),
        "q": labels.q_values(rewards),
        "death_share": [
            sum(
                labels.died(x, penalty, teacher["length"], teacher["discount"])
                for x in r
            )
            / len(r)
            for r in rewards
        ],
    }


def compare(reference, results, rollouts):
    """How far NetLogo's means are from the offline ones, in standard errors.

    reference: netlogo_result per state; results: Teacher.solve per state, with `rollouts`
    rollouts. If both draw from the same distribution, z has mean 0 and standard deviation 1.
    Actions whose reward never varied have no z; their largest difference is given instead.
    """
    z, constant = [], [0.0]
    for ref, res in zip(reference, results, strict=True):
        for q_ref, q, se in zip(ref["q"], res["q"], res["standard_error"], strict=True):
            variance = se**2 * rollouts
            if variance > 1e-9:
                z.append((q_ref - q) / math.sqrt(variance / ref["rollouts"] + se**2))
            else:
                constant.append(abs(q_ref - q))
    z = np.array(z)
    share = lambda results: float(np.mean([r["death_share"] for r in results]))
    return {
        "states": len(results),
        "z_mean": float(z.mean()),
        "z_sd": float(z.std()),
        "z_largest": float(abs(z).max()),
        "z_count": len(z),
        "constant_difference": max(constant),
        "death_share_netlogo": share(reference),
        "death_share": share(results),
    }


def write_fixture(path, chosen, config):
    """States with NetLogo's results, for the tests. chosen: rows."""
    states = [
        {"id": r["id"], "state": state_of(r), "netlogo": netlogo_result(r, config)}
        for r in chosen
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        "[\n"
        + ",\n".join(json.dumps(s, separators=(",", ":")) for s in states)
        + "\n]\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--set", required=True, dest="set_name")
    ap.add_argument("--species", choices=pipeline.SPECIES, action="append")
    ap.add_argument("--rollouts", type=int)
    ap.add_argument("--fixture")
    ap.add_argument("--states", type=int, default=60, help="per species, for --fixture")
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    rollouts = args.rollouts or config["teacher"]["offline_rollouts"]
    chosen = []
    for species in args.species or pipeline.SPECIES:
        rows = pipeline.read_rows(
            pipeline.ROOT / config["data_dir"] / "sets" / args.set_name / species
        )
        t0 = time.perf_counter()
        results = solve_rows(rows, config, rollouts)
        seconds = time.perf_counter() - t0
        c = compare([netlogo_result(r, config) for r in rows], results, rollouts)
        print(
            f"{args.set_name}/{species}: {c['states']} states, {rollouts} rollouts per action, {seconds:.0f} s\n"
            f"  NetLogo's means against these, in standard errors: mean {c['z_mean']:+.3f}, sd {c['z_sd']:.3f},"
            f" largest {c['z_largest']:.1f} of {c['z_count']}\n"
            f"  share of rollouts with a death: NetLogo {c['death_share_netlogo']:.5f}, here {c['death_share']:.5f}\n"
            f"  largest difference where the reward never varies: {c['constant_difference']:.1e}"
        )
        chosen += random.Random(f"fixture:{species}").sample(
            rows, min(args.states, len(rows))
        )
    if args.fixture:
        write_fixture(args.fixture, chosen, config)
        print(f"wrote {len(chosen)} states to {args.fixture}")


if __name__ == "__main__":
    main()
