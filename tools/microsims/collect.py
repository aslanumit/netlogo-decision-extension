"""Collect one data set from the config: runs NetLogo headless for each species.

Usage: python -m tools.microsims.collect --set sample [--species sheep] [--config <file>]
"""

import argparse
import time

from tools.microsims import pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config", default=str(pipeline.ROOT / "experiments/micro-sims/config.yaml")
    )
    ap.add_argument("--set", required=True, dest="set_name")
    ap.add_argument("--species", choices=pipeline.SPECIES, action="append")
    args = ap.parse_args()
    config = pipeline.load_config(args.config)
    for species in args.species or pipeline.SPECIES:
        t0 = time.perf_counter()
        out_dir = pipeline.run_collection(config, args.set_name, species)
        rows = pipeline.read_rows(out_dir)
        print(
            f"{args.set_name}/{species}: {len(rows)} examples in {time.perf_counter() - t0:.0f} s, {out_dir}"
        )


if __name__ == "__main__":
    main()
