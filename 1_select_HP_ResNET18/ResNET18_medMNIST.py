# =====================================================
# medmnist_resnet18_multidata.py
# Benchmark: BloodMNIST, PathMNIST, OrganAMNIST + ResNet-18
# =====================================================

import random
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any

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
from torchvision.models import resnet18
from tqdm.auto import tqdm
from medmnist import INFO
from medmnist import BloodMNIST, PathMNIST, OrganAMNIST

import subprocess


# =====================================================
# Configuration
# =====================================================

@dataclass
class SystemConfig:
    batch_size: int = 256
    num_workers: int = 4


@dataclass
class TrainingConfig:
    epochs: int = 100
    k_runs: int = 3


@dataclass
class EarlyStoppingConfig:
    patience: int = 10
    delta: float = 1e-4


@dataclass
class OptimizerConfig:
    lr_sgd: float = 0.01
    momentum_sgd: float = 0.9
    lr_rmsprop: float = 0.001
    lr_adam: float = 0.001
    lr_adamw: float = 0.001
    weight_decay_adamw: float = 1e-2


@dataclass
class BenchmarkConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)

    datasets: List[str] = field(
        default_factory=lambda: ["bloodmnist", "organamnist", "pathmnist"]
    )


# =====================================================
# Utils: Reproducibility, Device, Seed
# =====================================================

def seed_all(seed: int):
    """Sets seeds for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


_assigned_gpus = set()


def get_device(threshold_mb_free: int = 2000):
    """
    Automatically selects a GPU with enough free memory.
    If none is suitable, the CPU is used.
    """
    if not torch.cuda.is_available():
        print("No GPU available - using CPU.")
        return torch.device("cpu")

    def query_gpus():
        """Reads the free GPU memory via nvidia-smi."""
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
            ).decode().strip().split("\n")
            return [int(x) for x in output if x.strip()]
        except Exception:
            return []

    free_mem = query_gpus()

    if not free_mem:
        print("Could not query GPU memory - using CPU.")
        return torch.device("cpu")

    num_gpus = len(free_mem)
    available_gpus = [i for i in range(num_gpus) if i not in _assigned_gpus]

    if not available_gpus:
        print("All GPUs already assigned - using CPU.")
        return torch.device("cpu")

    best_gpu = max(available_gpus, key=lambda i: free_mem[i])
    best_mem = free_mem[best_gpu]

    if best_mem < threshold_mb_free:
        print("Not enough free GPU memory - using CPU.")
        return torch.device("cpu")

    _assigned_gpus.add(best_gpu)
    torch.cuda.set_device(best_gpu)

    gpu_name = torch.cuda.get_device_name(best_gpu)
    total_mem = torch.cuda.get_device_properties(best_gpu).total_memory / 1024 ** 2

    print(f"Using GPU {best_gpu+1} ({gpu_name}) - {best_mem} MB free of {total_mem:.0f} MB.")
    return torch.device(f"cuda:{best_gpu}")


# =====================================================
# MedMNIST Dataset Loader
# =====================================================

def get_medmnist_dataset(name: str):
    """Loads a MedMNIST dataset and returns the splits and metadata."""
    key = name.lower()

    ds_map = {
        "bloodmnist": BloodMNIST,
        "pathmnist": PathMNIST,
        "organamnist": OrganAMNIST,
    }

    dataset_cls = ds_map[key]
    info = INFO[key]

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
    """Creates DataLoaders for training, validation and test."""
    g = torch.Generator().manual_seed(seed_for_workers)

    def _worker_init_fn(worker_id):
        worker_seed = seed_for_workers + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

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


# =====================================================
# Model (ResNet-18 adapted for 28x28, NOT pretrained)
# =====================================================

class ResNet18(nn.Module):
    """
    Adapted ResNet-18 for small input images and a variable number of classes.
    """
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()

        base_model = resnet18(weights=None)

        base_model.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )

        base_model.maxpool = nn.Identity()
        base_model.fc = nn.Linear(base_model.fc.in_features, num_classes)

        self.model = base_model

    def forward(self, x):
        return self.model(x)


# =====================================================
# Early Stopping
# =====================================================

class EarlyStopper:
    """
    Stores the best weights and stops training when there is no further improvement.
    """
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = np.inf
        self.best_weights = None

    def early_stop(self, validation_loss: float, model_state_dict: Dict[str, torch.Tensor]) -> bool:
        """Checks whether training should stop early."""
        if validation_loss < self.best_loss - self.min_delta:
            self.best_loss = validation_loss
            self.best_weights = {k: v.detach().cpu().clone() for k, v in model_state_dict.items()}
            self.counter = 0
            return False

        self.counter += 1

        if self.counter >= self.patience:
            print(
                f"\nEarly stopping: validation loss did not improve significantly "
                f"for {self.patience} epochs."
            )
            return True

        return False


# =====================================================
# Training & Evaluation
# =====================================================

def train_one_epoch(model, loader, criterion, optimizer, device):
    """Runs one training epoch."""
    model.train()

    for images, labels in loader:
        if isinstance(labels, (list, tuple)):
            labels = labels[0]

        labels = labels.view(-1).long().to(device)
        images = images.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device) -> float:
    """Computes the mean validation loss."""
    model.eval()

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        if isinstance(labels, (list, tuple)):
            labels = labels[0]

        labels = labels.view(-1).long().to(device)
        images = images.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def evaluate(model, loader, device):
    """Produces predictions and probabilities for a DataLoader."""
    model.eval()

    softmax = nn.Softmax(dim=1)
    all_probs, all_preds, all_true = [], [], []

    for images, labels in loader:
        if isinstance(labels, (list, tuple)):
            labels = labels[0]

        labels = labels.view(-1).long()
        images = images.to(device)

        logits = model(images)
        probs = softmax(logits).cpu().numpy()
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
# Benchmark runner
# =====================================================

def run_benchmark(cfg: BenchmarkConfig) -> List[Dict[str, Any]]:
    """
    Runs the benchmark across all datasets and optimizers
    and aggregates the results over several runs.
    """
    device = get_device()
    all_results = []

    def fmt_pm(mean, std):
        """Formats values as mean ± standard deviation."""
        if np.isnan(mean) or np.isnan(std):
            return "nan ± nan"
        return f"{mean:.4f} ± {std:.4f}"

    for dataset_name in cfg.datasets:
        print(f"\nStarting benchmark for dataset: {dataset_name.upper()}")

        SEEDS = random.sample(range(0, 100), cfg.training.k_runs)
        print(f"Seeds: {SEEDS}")

        train_ds, val_ds, test_ds, in_channels, num_classes = get_medmnist_dataset(dataset_name)
        optimizers = ["SGD", "Adam", "RMSprop", "AdamW"]

        pbar = tqdm(
            total=None,
            desc=f"{dataset_name.upper()}",
            leave=True,
            unit="epochs",
        )

        def make_optimizer(name, params):
            """Creates the optimizer from the configuration."""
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
            run_metrics, run_times, run_epochs = [], [], []

            for seed in SEEDS:
                seed_all(seed)

                train_loader, val_loader, test_loader = make_loaders(
                    train_ds, val_ds, test_ds,
                    cfg.system.batch_size, cfg.system.num_workers, seed
                )

                model = ResNet18(in_channels, num_classes).to(device)
                optimizer = make_optimizer(opt_name, model.parameters())
                criterion = nn.CrossEntropyLoss()
                stopper = EarlyStopper(cfg.early_stopping.patience, cfg.early_stopping.delta)

                t0 = time.perf_counter()
                current_epochs = 0

                for epoch in range(cfg.training.epochs):
                    train_one_epoch(model, train_loader, criterion, optimizer, device)
                    val_loss = evaluate_loss(model, val_loader, criterion, device)

                    current_epochs += 1
                    pbar.update(1)

                    if stopper.early_stop(val_loss, model.state_dict()):
                        break

                t1 = time.perf_counter()

                if stopper.best_weights is not None:
                    best_weights_device = {k: v.to(device) for k, v in stopper.best_weights.items()}
                    model.load_state_dict(best_weights_device)

                y_true, y_pred, y_prob = evaluate(model, test_loader, device)

                run_times.append(t1 - t0)
                run_metrics.append(compute_metrics(y_true, y_pred, y_prob))
                run_epochs.append(current_epochs)

            df = pd.DataFrame(run_metrics)

            mean = df.mean(numeric_only=True)
            std = df.std(ddof=0, numeric_only=True)

            epo_mean = float(np.mean(run_epochs)) if len(run_epochs) > 0 else float("nan")
            epo_std = float(np.std(run_epochs, ddof=0)) if len(run_epochs) > 0 else float("nan")

            row_dict = {
                "Dataset": dataset_name,
                "Optimizer": opt_name,
                "Accuracy": fmt_pm(mean["accuracy"], std["accuracy"]),
                "BalancedAcc": fmt_pm(mean["balanced_accuracy"], std["balanced_accuracy"]),
                "Precision": fmt_pm(mean["macro_precision"], std["macro_precision"]),
                "Recall": fmt_pm(mean["macro_recall"], std["macro_recall"]),
                "F1-Score": fmt_pm(mean["macro_f1"], std["macro_f1"]),
                "AUC": fmt_pm(mean["macro_auc_roc"], std["macro_auc_roc"]),
                "Epochs_Mean": epo_mean,
                "Epochs_Std": epo_std,
                "Epochs_fmt": f"{epo_mean:.1f} ± {epo_std:.1f}"
                if not (np.isnan(epo_mean) or np.isnan(epo_std))
                else "nan ± nan",
                "Time_s": float(np.mean(run_times)) if len(run_times) > 0 else float("nan"),
            }

            all_results.append(row_dict)

        pbar.close()

    return all_results


# =====================================================
# Main
# =====================================================

if __name__ == "__main__":
    torch.set_float32_matmul_precision("medium")
    random.seed(0)
    cfg = BenchmarkConfig()

    print("Starting MedMNIST benchmark with NOT pretrained ResNet-18 and early stopping...")

    results_list = run_benchmark(cfg)

    print("\nBenchmark finished.")
    print(f"Number of results: {len(results_list)}")

    results_df = pd.DataFrame(results_list)

    print("\nResults as DataFrame (first 5 rows):")
    print(
        results_df[
            ["Dataset", "Optimizer", "Accuracy", "BalancedAcc", "Epochs_fmt", "Time_s"]
        ].head()
    )

    # results_list contains the complete results
