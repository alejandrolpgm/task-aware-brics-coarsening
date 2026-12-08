"""Reproduce the full benchmark: every dataset x method via run.py, then summarize.py.

    python run_all_experiments.py
    python run_all_experiments.py --rep-seeds 2000 2001 --model-seeds 9 99

Seeds default to config.yaml. Stops at the first failed run; summarize.py runs
only if every experiment finished successfully.
"""
import argparse
import subprocess
import sys
import time

DATASETS = ["ClinTox", "BACE", "BBBP", "SIDER", "Tox21", "HIV"]
METHODS = ["baseline", "coarsening"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rep-seeds", type=int, nargs="+", help="Override rep_seeds from the config")
    parser.add_argument("--model-seeds", type=int, nargs="+", help="Override model_seeds from the config")
    args = parser.parse_args()

    seed_args = []
    if args.rep_seeds:
        seed_args += ["--rep-seeds", *map(str, args.rep_seeds)]
    if args.model_seeds:
        seed_args += ["--model-seeds", *map(str, args.model_seeds)]

    start = time.perf_counter()
    for dataset in DATASETS:
        for method in METHODS:
            print(f"\n===== {dataset} | {method} =====", flush=True)
            cmd = [sys.executable, "run.py", "--dataset", dataset, "--method", method, *seed_args]
            subprocess.run(cmd, check=True)

    print(f"\nAll experiments finished in {(time.perf_counter() - start) / 60:.1f} min.", flush=True)
    subprocess.run([sys.executable, "summarize.py"], check=True)


if __name__ == "__main__":
    main()
