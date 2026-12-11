import random
import subprocess

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def seed_all(seed: int):
    """Sets seeds for Python, NumPy and PyTorch."""
    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Makes cuDNN behave as reproducibly as possible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(threshold_mb_free: int = 2000):
    """
    Selects the GPU with the most free memory, otherwise the CPU.
    Requires `nvidia-smi` to be available.
    """
    threshold_mb_free = int(threshold_mb_free)

    if not torch.cuda.is_available():
        print("No GPU available. Using CPU.")
        return torch.device("cpu")

    def query_gpus():
        """Queries the free memory of all available GPUs."""
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True,
            )
            lines = [x.strip() for x in output.splitlines() if x.strip()]
            return [int(x) for x in lines]
        except Exception as e:
            print(f"GPU query failed ({e}). Using CPU.")
            return []

    free_mem = query_gpus()

    if not free_mem:
        print("No GPU information found. Using CPU.")
        return torch.device("cpu")

    best_gpu = int(max(range(len(free_mem)), key=lambda i: free_mem[i]))
    best_mem = int(free_mem[best_gpu])

    if best_mem < threshold_mb_free:
        print(f"GPU {best_gpu} has only {best_mem} MB free. Using CPU.")
        return torch.device("cpu")

    torch.cuda.set_device(best_gpu)
    gpu_name = torch.cuda.get_device_name(best_gpu)

    print(f"Using GPU {best_gpu} ({gpu_name}) with {best_mem} MB free.")
    return torch.device(f"cuda:{best_gpu}")


class EarlyStopper:
    """Simple early stopper that keeps the best model weights."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.counter = 0
        self.best_loss = float("inf")
        self.best_weights = None

    def early_stop(self, validation_loss: float, model_weights):
        """Checks the validation loss to decide whether training should stop."""
        val = float(validation_loss)

        if val < self.best_loss - self.min_delta:
            self.best_loss = val
            self.best_weights = {k: v.detach().cpu().clone() for k, v in model_weights.items()}
            self.counter = 0
            return False

        self.counter += 1
        return self.counter >= self.patience


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Trains the model for one epoch and returns the mean loss."""
    model.train()

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        if isinstance(labels, (list, tuple)):
            labels = labels[0]

        images = images.to(device, non_blocking=True)
        labels = labels.view(-1).long().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()

        # Gradient clipping stabilizes training
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)

        optimizer.step()

        bs = int(images.size(0))
        total_loss += float(loss.item()) * bs
        total_samples += bs

    return total_loss / total_samples if total_samples > 0 else 0.0


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device):
    """Computes the mean loss on a dataset."""
    model.eval()

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        if isinstance(labels, (list, tuple)):
            labels = labels[0]

        images = images.to(device, non_blocking=True)
        labels = labels.view(-1).long().to(device, non_blocking=True)

        loss = criterion(model(images), labels)

        bs = int(images.size(0))
        total_loss += float(loss.item()) * bs
        total_samples += bs

    return total_loss / total_samples if total_samples > 0 else 0.0


@torch.no_grad()
def evaluate(model, loader, device):
    """Runs inference and returns true labels, predictions and probabilities."""
    model.eval()

    softmax = nn.Softmax(dim=1)
    all_probs, all_preds, all_true = [], [], []

    for images, labels in loader:
        if isinstance(labels, (list, tuple)):
            labels = labels[0]

        y_true = labels.view(-1).long().cpu().numpy()
        images = images.to(device, non_blocking=True)

        logits = model(images)
        probs = softmax(logits).detach().cpu().numpy()
        preds = np.argmax(probs, axis=1)

        all_probs.append(probs)
        all_preds.append(preds)
        all_true.append(y_true)

    return np.concatenate(all_true), np.concatenate(all_preds), np.concatenate(all_probs)


def compute_metrics(y_true, y_pred, y_prob):
    """Computes the key classification metrics."""
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }

    # If AUC-ROC cannot be computed, NaN is used
    try:
        m["macro_auc_roc"] = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except Exception:
        m["macro_auc_roc"] = float("nan")

    return m


def fmt_pm(mean, std):
    """Formats mean ± standard deviation with four decimal places."""
    if np.isnan(mean) or np.isnan(std):
        return "nan ± nan"
    return f"{mean:.4f} ± {std:.4f}"


def format_seconds_to_hms(seconds: float) -> str:
    """Formats seconds as HH:MM:SS."""
    seconds = int(round(float(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def print_final_table(all_results):
    """Prints a formatted final table to the terminal."""
    columns = [
        ("Dataset", "Dataset"),
        ("Optimizer", "Optimizer"),
        ("Accuracy", "Accuracy"),
        ("BalancedAcc", "BalancedAcc"),
        ("MacroPrecision", "MacroPrecision"),
        ("MacroRecall", "MacroRecall"),
        ("MacroF1", "MacroF1"),
        ("MacroAUC", "MacroAUC"),
        ("Time (HH:MM:SS)", "Time (HH:MM:SS)"),
    ]

    col_widths = [max(len(header), len(key)) + 2 for key, header in columns]
    table_width = sum(col_widths) + 3 * (len(columns) - 1)

    print("\n" + "=" * table_width)
    print("FINAL RESULTS: means and standard deviations across all seeds")

    header_parts = []
    for (_, header), width in zip(columns, col_widths):
        header_parts.append(f"{header:<{width}}")
    print(" | ".join(header_parts))

    print("-" * table_width)

    for r in all_results:
        row_parts = []
        for (key, _), width in zip(columns, col_widths):
            value = r.get(key, "")
            row_parts.append(f"{value:<{width}}")
        print(" | ".join(row_parts))

    print("=" * table_width)
