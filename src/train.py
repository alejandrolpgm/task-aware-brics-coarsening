"""Training and evaluation loops shared by all models."""
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(model, loader, epochs, lr, device):
    """Train with masked BCE (missing labels ignored). Returns mean seconds per epoch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    epoch_times = []

    for _ in range(epochs):
        t0 = time.perf_counter()
        model.train()
        for batch in loader:
            batch = batch.to(device)
            y = batch.y.float().view(batch.num_graphs, -1)
            mask = ~torch.isnan(y)
            if not mask.any():
                continue
            logits = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits[mask], y[mask])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(time.perf_counter() - t0)

    return float(np.mean(epoch_times))


@torch.no_grad()
def evaluate(model, loader, device):
    """Mean ROC-AUC over tasks; tasks with a single class in this split are skipped."""
    model.eval()
    ys, ps = [], []
    for batch in loader:
        batch = batch.to(device)
        ys.append(batch.y.float().view(batch.num_graphs, -1).cpu())
        ps.append(torch.sigmoid(model(batch.x, batch.edge_index, batch.batch)).cpu())
    y = torch.cat(ys).numpy()
    p = torch.cat(ps).numpy()

    aucs = []
    for t in range(y.shape[1]):
        mask = ~np.isnan(y[:, t])
        if len(np.unique(y[mask, t])) == 2:
            aucs.append(roc_auc_score(y[mask, t], p[mask, t]))
    return float(np.mean(aucs)) if aucs else float("nan")
