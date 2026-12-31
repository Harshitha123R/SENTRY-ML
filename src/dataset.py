"""MNIST (in-distribution) and Fashion-MNIST (OOD benchmark only)."""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from . import config


def get_transform():
    # Fashion-MNIST uses the SAME normalisation: at inference the model cannot
    # know which dataset an image came from.
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((config.MNIST_MEAN,), (config.MNIST_STD,)),
    ])


def split_indices(n: int, val_size: int, seed: int = config.SEED):
    """Disjoint, reproducible (train, validation) indices."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return perm[val_size:], perm[:val_size]


def get_mnist_loaders(batch_size: int = config.BATCH_SIZE):
    """Return train (50k), validation (10k) and test (10k) loaders."""
    tf = get_transform()
    full = datasets.MNIST(config.DATA_DIR, train=True, download=True, transform=tf)
    test = datasets.MNIST(config.DATA_DIR, train=False, download=True, transform=tf)
    train_idx, val_idx = split_indices(len(full), config.VAL_SIZE)
    shuffle_rng = torch.Generator().manual_seed(config.SEED)
    return (
        DataLoader(Subset(full, train_idx), batch_size, shuffle=True, generator=shuffle_rng),
        DataLoader(Subset(full, val_idx), batch_size),
        DataLoader(test, batch_size),
    )


def get_ood_test_loader(batch_size: int = config.BATCH_SIZE):
    """Fashion-MNIST test set. Used for evaluation only, never for training
    or threshold selection."""
    ds = datasets.FashionMNIST(config.DATA_DIR, train=False, download=True,
                               transform=get_transform())
    return DataLoader(ds, batch_size)
