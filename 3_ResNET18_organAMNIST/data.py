import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import INFO, OrganAMNIST


def get_medmnist_dataset(name: str):
    # In this project, this helper function is intended for OrganAMNIST only.
    name = str(name).strip().lower()
    if name != "organamnist":
        raise ValueError("This data loader is configured only for OrganAMNIST")

    # Load metadata and the matching dataset class
    info = INFO[name]
    dataset_cls = OrganAMNIST
    n_classes = int(info.get("n_classes") or len(info.get("label", {})))
    n_channels = 3

    # Same transforms for all splits
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * n_channels, [0.5] * n_channels),
    ])

    # Use the official MedMNIST splits for reproducible results
    train_ds = dataset_cls(split="train", transform=transform, download=True, as_rgb=True)
    val_ds = dataset_cls(split="val", transform=transform, download=True, as_rgb=True)
    test_ds = dataset_cls(split="test", transform=transform, download=True, as_rgb=True)

    return train_ds, val_ds, test_ds, n_channels, n_classes


def make_loaders(train_ds, val_ds, test_ds, batch_size, num_workers, seed_for_workers: int):
    # Convert inputs to integers
    batch_size = int(batch_size)
    num_workers = int(num_workers)
    seed_for_workers = int(seed_for_workers)

    # Validate input values
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    # Dedicated generator for deterministic shuffling
    g = torch.Generator().manual_seed(seed_for_workers)

    def _worker_init_fn(worker_id: int):
        # Sets seeds per worker for reproducible behavior
        worker_seed = seed_for_workers + int(worker_id)
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    # DataLoader for training data with shuffling
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        generator=g,
    )

    # DataLoader for validation data without shuffling
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        generator=g,   # optional, set for consistency
    )

    # DataLoader for test data without shuffling
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        generator=g,   # optional, set for consistency
    )

    return train_loader, val_loader, test_loader
