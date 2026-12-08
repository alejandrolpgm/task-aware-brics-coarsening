"""Run repeated scaffold CV for one dataset and one method.

    python run.py --dataset ClinTox --method baseline
    python run.py --dataset ClinTox --method coarsening
    python run.py --dataset ClinTox --method baseline --rep-seeds 2000 2001 --model-seeds 9

Seeds default to config.yaml. Each run is seeded with rep_seed + fold + model_seed.
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch_geometric.loader import DataLoader

from src.coarsening import add_clusters, build_super_dataset
from src.data import load_dataset, scaffold_folds
from src.models import BaselineGNN, SupernodeGNN, WarmupModel
from src.train import evaluate, seed_all, train


def run_baseline(train_set, test_set, num_targets, cfg, device, seed):
    bs = cfg["batch_size"]
    model = BaselineGNN(cfg["hidden_units"], num_targets).to(device)

    t0 = time.perf_counter()
    epoch_time = train(model, DataLoader(train_set, bs, shuffle=True), cfg["epochs"], cfg["lr"], device)
    total_time = time.perf_counter() - t0

    auc = evaluate(model, DataLoader(test_set, bs), device)
    return auc, total_time, epoch_time


def run_coarsening(train_set, test_set, num_targets, cfg, device, seed):
    bs, hidden = cfg["batch_size"], cfg["hidden_units"]
    warmup = WarmupModel(hidden, num_targets).to(device)

    t0 = time.perf_counter()
    # Stage 1: train a 1-layer atomic encoder.
    train(warmup, DataLoader(train_set, bs, shuffle=True), cfg["warmup_epochs"], cfg["lr"], device)

    # Stage 2: encode atoms and pool them into BRICS fragment supernodes (encoder frozen).
    seed_all(seed)
    super_train = build_super_dataset(warmup, train_set, bs, device)
    super_test = build_super_dataset(warmup, test_set, bs, device)

    # Stage 3: train the supernode GNN for the remaining epochs.
    seed_all(seed)
    model = SupernodeGNN(hidden, num_targets).to(device)
    epoch_time = train(model, DataLoader(super_train, bs, shuffle=True),
                       cfg["epochs"] - cfg["warmup_epochs"], cfg["lr"], device)
    total_time = time.perf_counter() - t0

    auc = evaluate(model, DataLoader(super_test, bs), device)
    return auc, total_time, epoch_time


METHODS = {"baseline": run_baseline, "coarsening": run_coarsening}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="MoleculeNet name, e.g. ClinTox, BBBP, BACE")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out-dir", default="results/raw")
    parser.add_argument("--rep-seeds", type=int, nargs="+", help="Override rep_seeds from the config")
    parser.add_argument("--model-seeds", type=int, nargs="+", help="Override model_seeds from the config")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.rep_seeds:
        cfg["rep_seeds"] = args.rep_seeds
    if args.model_seeds:
        cfg["model_seeds"] = args.model_seeds
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = load_dataset(args.dataset, args.data_root)
    data_list = add_clusters(dataset) if args.method == "coarsening" else list(dataset)
    smiles = [d.smiles for d in data_list]
    num_targets = data_list[0].y.view(1, -1).size(1)

    rows = []
    for rep_seed in cfg["rep_seeds"]:
        for fold, (train_idx, test_idx) in enumerate(scaffold_folds(smiles, rep_seed, cfg["n_folds"])):
            train_set = [data_list[i] for i in train_idx]
            test_set = [data_list[i] for i in test_idx]

            print(test_set[:5])

            for model_seed in cfg["model_seeds"]:
                seed = rep_seed + fold + model_seed
                seed_all(seed)
                auc, total_time, epoch_time = METHODS[args.method](
                    train_set, test_set, num_targets, cfg, device, seed)

                rows.append({
                    "dataset": args.dataset, "method": args.method,
                    "rep": rep_seed, "fold": fold, "model_seed": model_seed,
                    "test_auc": auc, "train_time_s": total_time, "epoch_time_s": epoch_time,
                })
                print(f"rep {rep_seed} | fold {fold} | seed {model_seed} | AUC {auc:.4f} | {total_time:.1f}s")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.dataset}_{args.method}.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
