import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import INFO, PathMNIST


def get_medmnist_dataset(name: str):
    """Loads the PathMNIST dataset including the three standard splits."""
    name = str(name).strip().lower()

    if name != "pathmnist":
        raise ValueError("This data loader is configured only for PathMNIST")

    info = INFO[name]
    dataset_cls = PathMNIST

    n_classes = int(info.get("n_classes") or len(info.get("label", {})))
    n_channels = 3

    # Same preprocessing for all data splits
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * n_channels, [0.5] * n_channels),
    ])

    train_ds = dataset_cls(split="train", transform=transform, download=True, as_rgb=True)
    val_ds = dataset_cls(split="val", transform=transform, download=True, as_rgb=True)
    test_ds = dataset_cls(split="test", transform=transform, download=True, as_rgb=True)

    return train_ds, val_ds, test_ds, n_channels, n_classes


def make_loaders(train_ds, val_ds, test_ds, batch_size, num_workers, seed_for_workers: int):
    """Creates DataLoaders for training, validation and test."""
    batch_size = int(batch_size)
    num_workers = int(num_workers)
    seed_for_workers = int(seed_for_workers)

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    # Generator for reproducible shuffling
    g = torch.Generator().manual_seed(seed_for_workers)

    def _worker_init_fn(worker_id: int):
        """Initializes the random seeds per worker."""
        worker_seed = seed_for_workers + int(worker_id)
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        generator=g,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        generator=g,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        generator=g,
    )

    return train_loader, val_loader, test_loader
