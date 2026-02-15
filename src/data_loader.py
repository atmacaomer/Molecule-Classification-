import os
import pickle
import torch
import numpy as np
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split

# Path setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(BASE_DIR, 'data')
FP_CACHE_PATH = os.path.join(DATA_ROOT, 'fingerprints.pkl')

SEED = 42


def load_dataset():
    def transform_to_float(data):
        data.x = data.x.to(torch.float32)
        data.y = data.y.to(torch.float32)
        return data

    dataset = MoleculeNet(
        root=DATA_ROOT,
        name='Tox21',
        transform=transform_to_float
    )
    return dataset


def get_split_indices(num_mols):
    indices = np.arange(num_mols)
    # 80/10/10 split
    train_idx, rem_idx = train_test_split(indices, test_size=0.2, random_state=SEED)
    val_idx, test_idx = train_test_split(rem_idx, test_size=0.5, random_state=SEED)
    return train_idx, val_idx, test_idx


def load_fingerprints():
    """
    Returns (X, y) as numpy arrays. 
    Manually caches the bit-vectors to disk to skip RDKit processing later.
    """
    # Check if cache exists
    if os.path.exists(FP_CACHE_PATH):
        print("Loading fingerprints...")
        with open(FP_CACHE_PATH, 'rb') as f:
            return pickle.load(f)

    # If not, generate them using the GNN dataset's SMILES
    print("Generating fingerprints...")
    dataset = load_dataset()
    train_idx, val_idx, test_idx = get_split_indices(len(dataset))

    def get_subset_fp(subset_indices):
        mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        fps, labels = [], []
        for i in subset_indices:
            data = dataset[i]
            mol = Chem.MolFromSmiles(data.smiles)
            fp = mfpgen.GetFingerprint(mol)
            fps.append(np.array(fp))
            labels.append(data.y.numpy())
        return np.array(fps), np.concatenate(labels)

    train_data = get_subset_fp(train_idx)
    val_data = get_subset_fp(val_idx)
    test_data = get_subset_fp(test_idx)

    return train_data, val_data, test_data


def get_gnn_loaders(batch_size=32):
    """
    Returns loaders for Train, Validation and Test for GNNs
    """
    dataset = load_dataset()
    train_idx, val_idx, test_idx = get_split_indices(len(dataset))
    
    train_dataset = dataset[train_idx.tolist()]
    val_dataset = dataset[val_idx.tolist()]
    test_dataset = dataset[test_idx.tolist()]

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader
