"""Run all eight configurations and five independent source seeds, one fit per process."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from prepare import run_cli, source_args
from train import ARCHS, SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New grid directory")
    args = source_args(parser)
    if args.prepared in args.output.parents:
        raise ValueError("Keep the output outside the prepared input directory")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for seed in SEEDS:
        env = dict(
            os.environ, PYTHONHASHSEED=str(seed), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
        )
        for arch in ARCHS:
            target = args.output / arch / f"seed_{seed}"
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).with_name("train.py")),
                "--prepared",
                str(args.prepared.resolve()),
                "--output",
                str(target),
                "--architecture",
                arch,
                "--seed",
                str(seed),
            ]
            subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    run_cli(main)
