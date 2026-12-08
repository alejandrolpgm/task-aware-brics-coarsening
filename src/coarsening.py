"""BRICS-based graph coarsening: atoms -> fragment supernodes (mean pooling)."""
import torch
from rdkit import Chem
from rdkit.Chem import BRICS
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import coalesce, scatter


def brics_clusters(smiles, num_atoms):
    """Assign each atom to a BRICS fragment. Returns a (num_atoms,) tensor of fragment ids."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol.GetNumAtoms() == num_atoms, f"Atom count mismatch for {smiles}"

    clusters = torch.zeros(num_atoms, dtype=torch.long)
    bonds = [mol.GetBondBetweenAtoms(a1, a2).GetIdx() for (a1, a2), _ in BRICS.FindBRICSBonds(mol)]
    if not bonds:  # no BRICS bonds: the whole molecule is one fragment
        return clusters

    fragmented = Chem.FragmentOnBonds(mol, bonds, addDummies=False)
    for cid, atoms in enumerate(Chem.GetMolFrags(fragmented)):
        clusters[list(atoms)] = cid
    return clusters


def add_clusters(dataset):
    """Attach BRICS fragment ids to every molecule as `data.clusters`."""
    data_list = []
    for data in dataset:
        data.clusters = brics_clusters(data.smiles, data.num_nodes)
        data_list.append(data)
    return data_list


def coarsen(x, edge_index, batch, clusters):
    """Mean-pool atom features into supernodes and merge edges between fragments.

    `clusters` holds per-molecule fragment ids; they are offset to be unique in the batch.
    Bonds inside a fragment become supernode self-loops (kept, as in the original method).
    Returns (x_coarse, edge_index_coarse, batch_coarse, clusters_per_graph).
    """
    num_graphs = int(batch.max()) + 1
    n_clusters = scatter(clusters, batch, dim=0, dim_size=num_graphs, reduce="max") + 1
    offsets = torch.cumsum(n_clusters, dim=0) - n_clusters
    cid = clusters + offsets[batch]
    total = int(n_clusters.sum())

    x_coarse = scatter(x, cid, dim=0, dim_size=total, reduce="mean")
    edge_index_coarse = coalesce(cid[edge_index], num_nodes=total)
    batch_coarse = torch.repeat_interleave(torch.arange(num_graphs, device=x.device), n_clusters)
    return x_coarse, edge_index_coarse, batch_coarse, n_clusters


@torch.no_grad()
def build_super_dataset(model, dataset, batch_size, device):
    """Encode atoms with the (trained, frozen) warm-up encoder and return coarsened graphs."""
    model.eval()
    super_graphs = []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        batch = batch.to(device)
        h = model.encode(batch.x, batch.edge_index)
        x_c, ei_c, batch_c, n_clusters = coarsen(h, batch.edge_index, batch.batch, batch.clusters)

        offsets = torch.cumsum(n_clusters, dim=0) - n_clusters
        edge_graph = batch_c[ei_c[0]]
        for g in range(batch.num_graphs):
            start, n = int(offsets[g]), int(n_clusters[g])
            super_graphs.append(Data(
                x=x_c[start:start + n].cpu(),
                edge_index=(ei_c[:, edge_graph == g] - start).cpu(),
                y=batch.y[g].view(1, -1).cpu(),
            ))
    return super_graphs
