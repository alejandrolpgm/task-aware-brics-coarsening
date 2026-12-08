"""Dataset loading and scaffold-based cross-validation folds."""
import numpy as np
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupKFold
from torch_geometric.datasets import MoleculeNet


def load_dataset(name, root="data"):
    """Load a MoleculeNet classification dataset through PyTorch Geometric."""
    return MoleculeNet(root, name=name)


def murcko_scaffold(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "NO_SCAFFOLD"
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)


def scaffold_folds(smiles_list, rep_seed, n_folds=5):
    """Scaffold k-fold CV: molecules sharing a Murcko scaffold stay in the same fold.

    Scaffolds are shuffled with `rep_seed` so each repetition yields different folds.
    Returns a list of (train_idx, test_idx) arrays.
    """
    scaffolds = np.array([murcko_scaffold(s) for s in smiles_list])
    shuffled = np.random.default_rng(rep_seed).permutation(np.unique(scaffolds))
    order = {scaffold: i for i, scaffold in enumerate(shuffled)}
    groups = np.array([order[s] for s in scaffolds])
    return list(GroupKFold(n_splits=n_folds).split(scaffolds, groups=groups))
