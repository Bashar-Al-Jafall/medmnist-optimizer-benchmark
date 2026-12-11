import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from medmnist import INFO, BloodMNIST


def get_medmnist_dataset(name: str):
    """Loads the BloodMNIST dataset including all splits."""
    name = str(name).strip().lower()
    if name != "bloodmnist":
        raise ValueError("This data loader is configured only for BloodMNIST")

    info = INFO[name]
    dataset_cls = BloodMNIST
    n_classes = int(info.get("n_classes") or len(info.get("label", {})))
    n_channels = 3

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * n_channels, [0.5] * n_channels),
    ])

    train_ds = dataset_cls(split="train", transform=transform, download=True, as_rgb=True)
    val_ds = dataset_cls(split="val", transform=transform, download=True, as_rgb=True)
    test_ds = dataset_cls(split="test", transform=transform, download=True, as_rgb=True)

    return train_ds, val_ds, test_ds, n_channels, n_classes


def make_loaders(train_ds, val_ds, test_ds, batch_size: int, num_workers: int, seed_for_workers: int):
    """Creates DataLoaders for training, validation and test."""
    if batch_size is None or int(batch_size) <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if num_workers is None or int(num_workers) < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")

    batch_size = int(batch_size)
    num_workers = int(num_workers)

    g = torch.Generator().manual_seed(int(seed_for_workers))

    def _worker_init_fn(worker_id: int):
        """Sets seeds for reproducible worker behavior."""
        worker_seed = int(seed_for_workers) + int(worker_id)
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
