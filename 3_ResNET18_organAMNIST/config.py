from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import os
import pandas as pd


@dataclass
class SystemConfig:
    batch_size: int = 64
    num_workers: int = 4


@dataclass
class TrainingConfig:
    epochs: int = 100
    k_runs: int = 5


@dataclass
class EarlyStoppingConfig:
    patience: int = 5
    delta: float = 1e-3


@dataclass
class ModelConfig:
    dropout: float = 0.0


@dataclass
class OptimizerHP:
    """Hyperparameters for a single optimizer."""
    lr: float
    weight_decay: float = 0.0
    momentum: Optional[float] = None
    alpha: Optional[float] = None


@dataclass
class OptimizerConfig:
    """
    Stores tuned hyperparameters per optimizer
    so that global values are not overwritten during benchmarking.
    """
    by_optimizer: Dict[str, OptimizerHP] = field(default_factory=dict)


@dataclass
class BenchmarkConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    dataset_name: str = "organamnist"
    optimizers: List[str] = field(default_factory=lambda: ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad"])


# Explicit mapping prevents errors caused by inconsistent spelling.
OPT_NAME_MAP = {
    "sgd": "sgd",
    "adam": "adam",
    "adamw": "adamw",
    "rmsprop": "rmsprop",
    "adagrad": "adagrad",
}


def _normalize_optimizer_name(name: str) -> str:
    """Normalizes the spelling of the optimizer name."""
    key = str(name).strip().lower()
    if key not in OPT_NAME_MAP:
        raise ValueError(f"Unknown optimizer '{name}'. Allowed: {sorted(OPT_NAME_MAP.keys())}")
    return OPT_NAME_MAP[key]


def load_and_apply_hp_from_csv(cfg: BenchmarkConfig, csv_path: str, current_optimizer: str) -> None:
    """
    Minimum required CSV columns:
      dataset, optimizer, lr

    Optional CSV columns:
      val_score_mean_last5, weight_decay, momentum, alpha, batch_size, dropout

    Behavior:
      - Filters rows by cfg.dataset_name (case-insensitive).
      - Selects the best row for the optimizer (highest val_score_mean_last5 if present).
      - Stores optimizer hyperparameters in cfg.optim.by_optimizer[optimizer].
      - Optionally applies:
          cfg.system.batch_size (if batch_size column exists)
          cfg.model.dropout     (if dropout column exists)
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"HP file not found: {csv_path}")

    # Load the CSV and clean up the column names
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # Check that the required columns are present
    required_cols = {"dataset", "optimizer", "lr"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    # Normalize values for comparison
    df["dataset"] = df["dataset"].astype(str).str.strip().str.lower()
    df["optimizer"] = df["optimizer"].astype(str).str.strip().str.lower()

    # Filter by the selected dataset
    ds = cfg.dataset_name.strip().lower()
    df = df[df["dataset"] == ds]
    if df.empty:
        raise ValueError(f"No rows found for dataset '{cfg.dataset_name}' in {csv_path}")

    # Select the matching optimizer
    opt = _normalize_optimizer_name(current_optimizer)
    match = df[df["optimizer"] == opt]
    if match.empty:
        raise ValueError(f"No entry found for optimizer '{current_optimizer}' (normalized: '{opt}') in {csv_path}")

    # If available, the best row is chosen by its score
    if "val_score_mean_last5" in match.columns:
        match = match.sort_values("val_score_mean_last5", ascending=False)

    row = match.iloc[0]

    def get_float(col: str, default: Any = None):
        """Reads a float value from the selected row."""
        if col in row.index and pd.notna(row[col]):
            return float(row[col])
        return default

    def get_int(col: str, default: Any = None):
        """Reads an integer value, even if it is stored as a float."""
        if col in row.index and pd.notna(row[col]):
            return int(float(row[col]))
        return default

    # Apply optional global parameters from the CSV
    bs = get_int("batch_size", None)
    if bs is not None:
        if bs <= 0:
            raise ValueError(f"Invalid batch_size in CSV: {bs}")
        cfg.system.batch_size = int(bs)

    do = get_float("dropout", None)
    if do is not None:
        if not (0.0 <= float(do) < 1.0):
            raise ValueError(f"Invalid dropout in CSV: {do} (expected 0.0 <= dropout < 1.0)")
        cfg.model.dropout = float(do)

    # Load optimizer-specific hyperparameters
    lr = get_float("lr", None)
    if lr is None or lr <= 0:
        raise ValueError(f"Invalid lr in CSV for optimizer '{current_optimizer}'")

    hp = OptimizerHP(
        lr=float(lr),
        weight_decay=float(get_float("weight_decay", 0.0)),
    )

    if opt in ("sgd", "rmsprop"):
        hp.momentum = get_float("momentum", 0.0)

    if opt == "rmsprop":
        hp.alpha = get_float("alpha", 0.99)

    cfg.optim.by_optimizer[opt] = hp

    msg = f"Loaded HPs for {opt.upper()} on {cfg.dataset_name}: lr={hp.lr}, wd={hp.weight_decay}"
    if opt in ("sgd", "rmsprop"):
        msg += f", momentum={hp.momentum}"
    if opt == "rmsprop":
        msg += f", alpha={hp.alpha}"
    if bs is not None:
        msg += f" | batch_size={cfg.system.batch_size}"
    if do is not None:
        msg += f" | dropout={cfg.model.dropout}"
    print(msg)
