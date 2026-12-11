import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm
from sklearn.metrics import confusion_matrix

from config import BenchmarkConfig, load_and_apply_hp_from_csv
from data import get_medmnist_dataset, make_loaders
from model import ResNet18
from training import (
    seed_all,
    get_device,
    EarlyStopper,
    train_one_epoch,
    evaluate_loss,
    evaluate,
    compute_metrics,
    fmt_pm,
    format_seconds_to_hms,
    print_final_table,
)

GLOBAL_SEED = 42

_OPT_NAME_MAP = {
    "sgd": "sgd",
    "adam": "adam",
    "adamw": "adamw",
    "rmsprop": "rmsprop",
    "adagrad": "adagrad",
}


def _normalize_optimizer_name(name: str) -> str:
    """Normalizes the name of an optimizer."""
    key = str(name).strip().lower()
    if key not in _OPT_NAME_MAP:
        raise ValueError(f"Unknown optimizer '{name}'. Allowed: {sorted(_OPT_NAME_MAP.keys())}")
    return _OPT_NAME_MAP[key]


def _safe_token(s: str) -> str:
    """Makes strings safe for file names on any operating system."""
    s = str(s)
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)


def run_benchmark_single_dataset(cfg: BenchmarkConfig, csv_path: str):
    """Runs the benchmark for a single dataset."""
    dataset_name = cfg.dataset_name.strip().lower()

    output_dir = os.path.join("results", dataset_name)
    os.makedirs(output_dir, exist_ok=True)

    # Fixes the selection of run seeds for reproducible benchmarks
    random.seed(GLOBAL_SEED)

    device = get_device()

    all_results = []
    per_run_rows = []
    summary_rows = []
    epoch_logs = []

    print(f"\nStarting benchmark for dataset: {dataset_name.upper()}")

    seeds = random.sample(range(0, 100), cfg.training.k_runs)
    print(f"Global seed for seed selection: {GLOBAL_SEED}")
    print(f"Seeds for {cfg.training.k_runs} runs: {seeds}")

    train_ds, val_ds, test_ds, in_channels, num_classes = get_medmnist_dataset(dataset_name)
    optimizers = cfg.optimizers

    def make_optimizer(opt_key: str, params, hp):
        """Creates a PyTorch optimizer from the loaded hyperparameters."""
        wd = float(hp.weight_decay) if hp.weight_decay is not None else 0.0

        if opt_key == "sgd":
            return optim.SGD(
                params,
                lr=float(hp.lr),
                momentum=float(hp.momentum) if hp.momentum is not None else 0.0,
                weight_decay=wd,
            )

        if opt_key == "adam":
            return optim.Adam(params, lr=float(hp.lr), weight_decay=wd)

        if opt_key == "adamw":
            return optim.AdamW(params, lr=float(hp.lr), weight_decay=wd)

        if opt_key == "rmsprop":
            return optim.RMSprop(
                params,
                lr=float(hp.lr),
                alpha=float(hp.alpha) if hp.alpha is not None else 0.99,
                momentum=float(hp.momentum) if hp.momentum is not None else 0.0,
                weight_decay=wd,
            )

        if opt_key == "adagrad":
            return optim.Adagrad(params, lr=float(hp.lr), weight_decay=wd)

        raise ValueError(f"Unknown optimizer key: {opt_key}")

    # Early stopping is only allowed after a minimum share of the epochs
    min_epochs = max(1, int(0.20 * cfg.training.epochs))

    for opt_name in optimizers:
        load_and_apply_hp_from_csv(cfg, csv_path, opt_name)

        opt_key = _normalize_optimizer_name(opt_name)

        if opt_key not in cfg.optim.by_optimizer:
            raise ValueError(f"Hyperparameters not found for optimizer '{opt_name}' after CSV loading")

        hp = cfg.optim.by_optimizer[opt_key]

        if cfg.system.batch_size <= 0:
            raise ValueError(f"Invalid batch_size: {cfg.system.batch_size}")
        if hp.lr is None or float(hp.lr) <= 0:
            raise ValueError(f"Invalid lr for optimizer '{opt_name}': {hp.lr}")

        dropout = float(cfg.model.dropout)

        run_metrics = []
        run_times = []

        total_steps = cfg.training.k_runs * cfg.training.epochs

        with tqdm(
            total=total_steps,
            desc=f"{dataset_name.upper()} | {opt_name}",
            unit="epoch",
            leave=True,
        ) as pbar:

            for run_idx, seed in enumerate(seeds, start=1):
                seed_all(seed)

                train_loader, val_loader, test_loader = make_loaders(
                    train_ds,
                    val_ds,
                    test_ds,
                    cfg.system.batch_size,
                    cfg.system.num_workers,
                    seed,
                )

                model = ResNet18(
                    in_channels=in_channels,
                    num_classes=num_classes,
                    dropout=dropout,
                ).to(device)

                criterion = nn.CrossEntropyLoss()
                optimizer = make_optimizer(opt_key, model.parameters(), hp)

                # Reduces the learning rate when the validation loss stops improving
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=0.5,
                    patience=2,
                    threshold=float(cfg.early_stopping.delta),
                    min_lr=1e-6,
                )

                stopper = EarlyStopper(cfg.early_stopping.patience, cfg.early_stopping.delta)

                t0 = time.perf_counter()
                used_epochs = 0

                for _ in range(cfg.training.epochs):
                    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
                    val_loss = evaluate_loss(model, val_loader, criterion, device)
                    used_epochs += 1

                    scheduler.step(val_loss)
                    current_lr = float(optimizer.param_groups[0]["lr"])

                    epoch_logs.append(
                        {
                            "dataset": dataset_name,
                            "optimizer": opt_name,
                            "seed": int(seed),
                            "epoch": int(used_epochs),
                            "train_loss": float(train_loss),
                            "val_loss": float(val_loss),
                            "lr": current_lr,
                            "batch_size": int(cfg.system.batch_size),
                            "dropout": float(dropout),
                        }
                    )

                    pbar.set_postfix(
                        {
                            "run": f"{run_idx}/{len(seeds)}",
                            "epoch": used_epochs,
                            "val_loss": f"{val_loss:.4f}",
                            "lr": f"{current_lr:.2e}",
                            "bs": int(cfg.system.batch_size),
                            "do": float(dropout),
                        }
                    )
                    pbar.update(1)

                    if used_epochs >= min_epochs and stopper.early_stop(val_loss, model.state_dict()):
                        break

                t1 = time.perf_counter()

                if stopper.best_weights is not None:
                    model.load_state_dict(stopper.best_weights)
                    model.to(device)

                y_true, y_pred, y_prob = evaluate(model, test_loader, device)

                runtime_seconds = t1 - t0
                run_times.append(runtime_seconds)

                metrics_run = compute_metrics(y_true, y_pred, y_prob)
                run_metrics.append(metrics_run)

                cm = confusion_matrix(y_true, y_pred)
                cm_name = f"confusion_{_safe_token(dataset_name)}_{_safe_token(opt_name)}_seed{seed}.csv"
                pd.DataFrame(cm).to_csv(os.path.join(output_dir, cm_name), index=False, header=False)

                per_run_rows.append(
                    {
                        "dataset": dataset_name,
                        "optimizer": opt_name,
                        "seed": int(seed),
                        "epochs_run": int(used_epochs),
                        "runtime_seconds": float(runtime_seconds),
                        "accuracy": float(metrics_run["accuracy"]),
                        "balanced_accuracy": float(metrics_run["balanced_accuracy"]),
                        "macro_precision": float(metrics_run["macro_precision"]),
                        "macro_recall": float(metrics_run["macro_recall"]),
                        "macro_f1": float(metrics_run["macro_f1"]),
                        "macro_auc_roc": float(metrics_run["macro_auc_roc"]),
                        "lr_init": float(hp.lr),
                        "lr_final": float(optimizer.param_groups[0]["lr"]),
                        "weight_decay": float(hp.weight_decay),
                        "batch_size": int(cfg.system.batch_size),
                        "momentum": (float(hp.momentum) if hp.momentum is not None else None),
                        "alpha": (float(hp.alpha) if hp.alpha is not None else None),
                        "dropout": float(dropout),
                    }
                )

            pbar.total = pbar.n
            pbar.refresh()

        df = pd.DataFrame(run_metrics)

        mean = df.mean(numeric_only=True)
        std = df.std(ddof=1, numeric_only=True)

        total_time_seconds = float(np.sum(run_times)) if run_times else 0.0
        total_time_str = format_seconds_to_hms(total_time_seconds)

        all_results.append(
            {
                "Dataset": dataset_name,
                "Optimizer": opt_name,
                "Accuracy": fmt_pm(mean["accuracy"], std["accuracy"]),
                "BalancedAcc": fmt_pm(mean["balanced_accuracy"], std["balanced_accuracy"]),
                "MacroPrecision": fmt_pm(mean["macro_precision"], std["macro_precision"]),
                "MacroRecall": fmt_pm(mean["macro_recall"], std["macro_recall"]),
                "MacroF1": fmt_pm(mean["macro_f1"], std["macro_f1"]),
                "MacroAUC": fmt_pm(mean["macro_auc_roc"], std["macro_auc_roc"]),
                "Time (HH:MM:SS)": total_time_str,
            }
        )

        summary_rows.append(
            {
                "dataset": dataset_name,
                "optimizer": opt_name,
                "mean_accuracy": float(mean["accuracy"]),
                "std_accuracy": float(std["accuracy"]),
                "mean_balanced_accuracy": float(mean["balanced_accuracy"]),
                "std_balanced_accuracy": float(std["balanced_accuracy"]),
                "mean_macro_precision": float(mean["macro_precision"]),
                "std_macro_precision": float(std["macro_precision"]),
                "mean_macro_recall": float(mean["macro_recall"]),
                "std_macro_recall": float(std["macro_recall"]),
                "mean_macro_f1": float(mean["macro_f1"]),
                "std_macro_f1": float(std["macro_f1"]),
                "mean_macro_auc_roc": float(mean["macro_auc_roc"]),
                "std_macro_auc_roc": float(std["macro_auc_roc"]),
                "total_runtime_seconds": float(total_time_seconds),
                "batch_size": int(cfg.system.batch_size),
                "dropout": float(dropout),
            }
        )

    print_final_table(all_results)

    if per_run_rows:
        pd.DataFrame(per_run_rows).to_csv(os.path.join(output_dir, "results_per_run.csv"), index=False)

    if epoch_logs:
        pd.DataFrame(epoch_logs).to_csv(os.path.join(output_dir, "epoch_logs.csv"), index=False)

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(os.path.join(output_dir, "results_summary.csv"), index=False)

    return all_results


if __name__ == "__main__":
    torch.set_float32_matmul_precision("medium")

    cfg = BenchmarkConfig()
    cfg.dataset_name = "pathmnist"

    here = os.path.dirname(os.path.abspath(__file__))
    csv_file_path = os.path.join(here, "optuna_best_params_pathmnist.csv")

    run_benchmark_single_dataset(cfg, csv_file_path)
