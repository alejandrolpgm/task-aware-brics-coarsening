"""Aggregate raw per-seed results into a per-dataset, per-method summary table.

Seeds are averaged within each fold; mean and std are then taken over the folds.
Writes results/summary.csv (over all folds) and results/summary_per_rep.csv (per rep_seed).

    python summarize.py
"""
from pathlib import Path

import pandas as pd

RAW_DIR = Path("results/raw")
OUT_PATH = Path("results/summary.csv")
PER_REP_PATH = Path("results/summary_per_rep.csv")

df = pd.concat(pd.read_csv(f) for f in sorted(RAW_DIR.glob("*.csv")))

per_fold = (df.groupby(["dataset", "method", "rep", "fold"], as_index=False)
              [["test_auc", "train_time_s", "epoch_time_s"]].mean())

summary = per_fold.groupby(["dataset", "method"]).agg(
    auc_mean=("test_auc", "mean"),
    auc_std=("test_auc", "std"),
    train_time_s=("train_time_s", "mean"),
    epoch_time_s=("epoch_time_s", "mean"),
    n_folds=("test_auc", "size"),
).round(4)

summary.to_csv(OUT_PATH)
print(summary.to_string())

per_fold.to_csv(PER_REP_PATH)
print()
print(per_fold.to_string())
