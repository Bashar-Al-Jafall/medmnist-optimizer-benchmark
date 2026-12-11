# =====================================================
# medmnist_lenet_multidata_fixed.py
# Benchmark: BloodMNIST, PathMNIST, OrganAMNIST + LeNet-5
# Fix: robust label handling for batch_size = 1
# =====================================================

# Standard library
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional

# Third-party libraries
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm


# =====================================================
# Configuration
# =====================================================

@dataclass
class SystemConfig:
    """Configuration for the DataLoader and system parameters."""
    batch_size: int = 64
    num_workers: int = 2


@dataclass
class TrainingConfig:
    """Configuration of the training process."""
    epochs: int = 60
    k_runs: int = 5


@dataclass
class OptimizerConfig:
    """Hyperparameters of the optimizers used."""
    lr_sgd: float = 0.01
    momentum_sgd: float = 0.9
    lr_rmsprop: float = 0.001
    lr_adam: float = 0.001
    lr_adamw: float = 0.001
    weight_decay_adamw: float = 1e-2


@dataclass
class BenchmarkConfig:
    """Central configuration of the benchmark."""
    # default_factory creates separate instances for each configuration
    # (Python 3.11+ no longer allows instances as default values)
    system: SystemConfig = field(default_factory=SystemConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    datasets: Optional[List[str]] = None

    def __post_init__(self):
        """Sets the default datasets if none were given."""
        if self.datasets is None:
            self.datasets = ["organamnist", "pathmnist", "bloodmnist"]


# =====================================================
# Helper functions
# =====================================================

def seed_all(seed: int):
    """Sets all relevant seeds for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Returns CUDA if available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================
# MedMNIST dataset
# =====================================================

def get_medmnist_dataset(name: str, seed: int):
    """
    Loads a MedMNIST dataset and returns the splits as well as
    the number of channels and classes.

    Note:
        The parameter `seed` is kept for compatibility,
        but is not used in this function.
    """
    from medmnist import INFO
    from medmnist import BloodMNIST, PathMNIST, OrganAMNIST

    ds_map = {
        "bloodmnist": BloodMNIST,
        "pathmnist": PathMNIST,
        "organamnist": OrganAMNIST
    }

    dataset_cls = ds_map[name.lower()]
    info = INFO[name.lower()]

    # Determine the number of classes depending on the INFO structure
    if "n_classes" in info:
        n_classes = int(info["n_classes"])
    elif "label" in info and isinstance(info["label"], dict):
        n_classes = len(info["label"])
    elif "labels" in info and isinstance(info["labels"], (dict, list, tuple)):
        n_classes = len(info["labels"])
    else:
        raise KeyError(f"Could not infer n_classes from info keys: {info.keys()}")

    n_channels = 3

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5] * n_channels, [0.5] * n_channels),
    ])

    train_ds = dataset_cls(split="train", transform=transform, download=True, as_rgb=True)
    val_ds = dataset_cls(split="val", transform=transform, download=True, as_rgb=True)
    test_ds = dataset_cls(split="test", transform=transform, download=True, as_rgb=True)

    return train_ds, val_ds, test_ds, n_channels, n_classes


def make_loaders(train_ds, val_ds, test_ds, batch_size, num_workers, seed_for_workers: int):
    """Creates deterministic DataLoaders for training, validation and test."""
    g = torch.Generator().manual_seed(seed_for_workers)

    def _worker_init_fn(worker_id):
        """Initializes each worker with a fixed seed."""
        worker_seed = seed_for_workers + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        generator=g
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        generator=g
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=_worker_init_fn,
        generator=g
    )

    return train_loader, val_loader, test_loader


# =====================================================
# Model: LeNet-5
# =====================================================

class LeNet5(nn.Module):
    """LeNet-5 for 3-channel 28x28 inputs with a variable number of classes."""

    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, 6, kernel_size=5)
        self.pool1 = nn.AvgPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool2 = nn.AvgPool2d(2, 2)
        self.relu = nn.ReLU(inplace=True)

        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        """Defines the forward pass of the model."""
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.fc3(x)


# =====================================================
# Training and evaluation
# =====================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Trains the model for one epoch."""
    model.train()

    for images, labels in loader:
        if isinstance(labels, (list, tuple)):
            labels = labels[0]

        # view(-1) also stays stable for batch_size = 1
        labels = labels.view(-1).long().to(device)
        images = images.to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate(model, loader, device):
    """Runs an evaluation and returns labels, predictions and probabilities."""
    model.eval()
    softmax = nn.Softmax(dim=1)

    all_probs, all_preds, all_true = [], [], []

    for images, labels in loader:
        if isinstance(labels, (list, tuple)):
            labels = labels[0]

        labels = labels.view(-1).long()
        probs = softmax(model(images.to(device))).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        all_probs.append(probs)
        all_preds.append(preds)
        all_true.append(labels.numpy())

    return np.concatenate(all_true), np.concatenate(all_preds), np.concatenate(all_probs)


def compute_metrics(y_true, y_pred, y_prob):
    """Computes the classification metrics used."""
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }

    try:
        m["macro_auc_roc"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except Exception:
        m["macro_auc_roc"] = float("nan")

    return m


# =====================================================
# Output formatting
# =====================================================

def fmt_pm(mean, std):
    """Formats values as 'mean ± standard deviation'."""
    if np.isnan(mean) or np.isnan(std):
        return "nan ± nan"
    return f"{mean:.4f} ± {std:.4f}"


# =====================================================
# Benchmark run
# =====================================================

def run_benchmark(cfg: BenchmarkConfig):
    """Runs the benchmark across all datasets and optimizers."""
    device = get_device()
    all_results = []

    for dataset_name in cfg.datasets:
        print(f"\nStarting benchmark for dataset: {dataset_name.upper()}")

        SEEDS = random.sample(range(0, 11), cfg.training.k_runs)
        print(f"Seeds: {SEEDS}")

        train_ds, val_ds, test_ds, in_channels, num_classes = get_medmnist_dataset(dataset_name, SEEDS[0])

        optimizers = ["SGD", "Adam", "RMSprop", "AdamW"]
        ds_results = []

        total_steps = len(optimizers) * cfg.training.k_runs * cfg.training.epochs
        pbar = tqdm(total=total_steps, desc=f"{dataset_name.upper()}", leave=True)

        def make_optimizer(name, params):
            """Creates the requested optimizer from the configuration."""
            opt = cfg.optim

            if name == "SGD":
                return optim.SGD(params, lr=opt.lr_sgd, momentum=opt.momentum_sgd)
            if name == "RMSprop":
                return optim.RMSprop(params, lr=opt.lr_rmsprop)
            if name == "Adam":
                return optim.Adam(params, lr=opt.lr_adam)
            if name == "AdamW":
                return optim.AdamW(params, lr=opt.lr_adamw, weight_decay=opt.weight_decay_adamw)

            raise ValueError(name)

        for opt_name in optimizers:
            run_metrics, run_times = [], []

            for seed in SEEDS:
                seed_all(seed)

                train_loader, val_loader, test_loader = make_loaders(
                    train_ds, val_ds, test_ds,
                    cfg.system.batch_size, cfg.system.num_workers, seed
                )

                model = LeNet5(in_channels, num_classes).to(device)
                optimizer = make_optimizer(opt_name, model.parameters())
                criterion = nn.CrossEntropyLoss()

                t0 = time.perf_counter()

                for _ in range(cfg.training.epochs):
                    train_one_epoch(model, train_loader, criterion, optimizer, device)
                    pbar.update(1)

                y_true, y_pred, y_prob = evaluate(model, test_loader, device)

                t1 = time.perf_counter()
                run_times.append(t1 - t0)
                run_metrics.append(compute_metrics(y_true, y_pred, y_prob))

            df = pd.DataFrame(run_metrics)
            mean, std = df.mean(numeric_only=True), df.std(ddof=1, numeric_only=True)

            row_str = {
                "Dataset": dataset_name,
                "Optimizer": opt_name,
                "Accuracy": fmt_pm(mean["accuracy"], std["accuracy"]),
                "BalancedAcc": fmt_pm(mean["balanced_accuracy"], std["balanced_accuracy"]),
                "Precision": fmt_pm(mean["macro_precision"], std["macro_precision"]),
                "Recall": fmt_pm(mean["macro_recall"], std["macro_recall"]),
                "F1-Score": fmt_pm(mean["macro_f1"], std["macro_f1"]),
                "AUC": fmt_pm(mean["macro_auc_roc"], std["macro_auc_roc"]),
                "Time (s)": f"{np.mean(run_times):.2f}",
            }

            ds_results.append(row_str)
            all_results.append(row_str)

        pbar.close()

        print(f"\n{'=' * 150}")
        print(f"RESULTS for {dataset_name.upper()}")
        print(
            f"{'Optimizer':<10} | {'Accuracy':<18} | {'BalancedAcc':<18} | "
            f"{'Precision':<18} | {'Recall':<18} | {'F1-Score':<18} | {'AUC':<18} | {'Time (s)':<10}"
        )
        print("-" * 150)

        for r in ds_results:
            print(
                f"{r['Optimizer']:<10} | {r['Accuracy']:<18} | {r['BalancedAcc']:<18} | "
                f"{r['Precision']:<18} | {r['Recall']:<18} | {r['F1-Score']:<18} | "
                f"{r['AUC']:<18} | {r['Time (s)']:<10}"
            )

        print("=" * 150)

    return all_results


# =====================================================
# Entry point
# =====================================================

if __name__ == "__main__":
    cfg = BenchmarkConfig()
    run_benchmark(cfg)
