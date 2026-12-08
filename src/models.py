"""GIN models: atomic baseline, atomic warm-up encoder, and supernode GNN."""
import torch
import torch.nn as nn
from torch_geometric.nn import AttentionalAggregation, GINConv

# Categorical atom features produced by PyG's `from_smiles` (x_map):
# atomic_num, chirality, degree, formal_charge, num_hs, num_radical_electrons,
# hybridization, is_aromatic, is_in_ring.
NUM_CATEGORIES = [119, 9, 11, 12, 9, 5, 8, 2, 2]
EMB_DIMS = [16, 4, 4, 4, 4, 2, 4, 2, 2]


class AtomEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(NUM_CATEGORIES, EMB_DIMS))
        self.out_dim = sum(EMB_DIMS)

    def forward(self, x):
        x = x.long()
        return torch.cat([emb(x[:, i]) for i, emb in enumerate(self.embeddings)], dim=-1)


def gin_layer(in_dim, out_dim):
    return GINConv(
        nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim), 
            nn.ReLU(), 
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            ))


class Head(nn.Module):
    """Attention readout followed by the prediction MLP."""

    def __init__(self, hidden, num_targets):
        super().__init__()
        self.pool = AttentionalAggregation(nn.Linear(hidden, 1))
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden // 2, num_targets),
        )

    def forward(self, x, batch):
        return self.mlp(self.pool(x, batch))


class BaselineGNN(nn.Module):
    """Atom-level model: embedding -> 2 GIN layers -> readout."""

    def __init__(self, hidden, num_targets):
        super().__init__()
        self.embedding = AtomEmbedding()
        self.conv1 = gin_layer(self.embedding.out_dim, hidden)
        self.conv2 = gin_layer(hidden, hidden)
        self.head = Head(hidden, num_targets)

    def forward(self, x, edge_index, batch):
        x = self.embedding(x)
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return self.head(x, batch)


class WarmupModel(nn.Module):
    """Atom-level model with 1 GIN layer, trained briefly to obtain an atom encoder."""

    def __init__(self, hidden, num_targets):
        super().__init__()
        self.embedding = AtomEmbedding()
        self.conv = gin_layer(self.embedding.out_dim, hidden)
        self.head = Head(hidden, num_targets)

    def encode(self, x, edge_index):
        return self.conv(self.embedding(x), edge_index)

    def forward(self, x, edge_index, batch):
        return self.head(self.encode(x, edge_index), batch)


class SupernodeGNN(nn.Module):
    """Fragment-level model: 2 GIN layers on supernode embeddings -> readout."""

    def __init__(self, hidden, num_targets):
        super().__init__()
        self.conv1 = gin_layer(hidden, hidden)
        self.conv2 = gin_layer(hidden, hidden)
        self.head = Head(hidden, num_targets)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        return self.head(x, batch)
