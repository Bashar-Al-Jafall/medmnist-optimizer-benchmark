from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import os
import pandas as pd


# -------------------------
# Configuration dataclasses
# -------------------------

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
    Stores tuned hyperparameters per optimizer so that global values
    are not overwritten during benchmarking.
    """
    by_optimizer: Dict[str, OptimizerHP] = field(default_factory=dict)


@dataclass
class BenchmarkConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimizerConfig = field(default_factory=OptimizerConfig)
    dataset_name: str = "bloodmnist"
    optimizers: List[str] = field(default_factory=lambda: ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad"])


# -------------------------
# Mapping of optimizer names
# -------------------------

OPT_NAME_MAP = {
    "sgd": "sgd",
    "adam": "adam",
    "adamw": "adamw",
    "rmsprop": "rmsprop",
    "adagrad": "adagrad",
}


def _normalize_optimizer_name(name: str) -> str:
    """Normalizes the optimizer name."""
    key = str(name).strip().lower()
    if key not in OPT_NAME_MAP:
        raise ValueError(
            f"Unknown optimizer '{name}'. Allowed: {sorted(set(OPT_NAME_MAP.values()))}"
        )
    return OPT_NAME_MAP[key]


# -------------------------
# CSV-Loader
# -------------------------

def load_and_apply_hp_from_csv(cfg: BenchmarkConfig, csv_path: str, current_optimizer: str) -> None:
    """
    Loads hyperparameters from a CSV file, filters by dataset and optimizer
    and applies the matching configuration to cfg.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"HP file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    required_cols = {"dataset", "optimizer", "lr"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df["dataset"] = df["dataset"].astype(str).str.strip().str.lower()
    df["optimizer"] = df["optimizer"].astype(str).str.strip().str.lower()

    ds = cfg.dataset_name.strip().lower()
    df = df[df["dataset"] == ds]
    if df.empty:
        raise ValueError(f"No rows found for dataset '{cfg.dataset_name}' in {csv_path}")

    opt = _normalize_optimizer_name(current_optimizer)
    match = df[df["optimizer"] == opt]
    if match.empty:
        raise ValueError(
            f"No entry found for optimizer '{current_optimizer}' (normalized: '{opt}') in {csv_path}"
        )

    if "val_score_mean_last5" in match.columns:
        match = match.sort_values("val_score_mean_last5", ascending=False)

    row = match.iloc[0]

    def get_float(col: str, default: Any = None) -> Any:
        """Reads a float value from the selected row."""
        if col in row.index and pd.notna(row[col]):
            return float(row[col])
        return default

    def get_int(col: str, default: Any = None) -> Any:
        """Reads an integer value from the selected row."""
        if col in row.index and pd.notna(row[col]):
            return int(float(row[col]))
        return default

    bs = get_int("batch_size", None)
    if bs is not None:
        if bs <= 0:
            raise ValueError(f"Invalid batch_size in CSV: {bs}")
        cfg.system.batch_size = bs

    do = get_float("dropout", None)
    if do is not None:
        if not (0.0 <= do < 1.0):
            raise ValueError(f"Invalid dropout in CSV: {do} (expected 0.0 <= dropout < 1.0)")
        cfg.model.dropout = float(do)

    lr = get_float("lr", None)
    if lr is None or lr <= 0:
        raise ValueError(f"Invalid lr in CSV for optimizer '{current_optimizer}': {lr}")

    hp = OptimizerHP(
        lr=float(lr),
        weight_decay=float(get_float("weight_decay", 0.0)),
    )

    if opt in ("sgd", "rmsprop"):
        hp.momentum = get_float("momentum", 0.0)

    if opt == "rmsprop":
        hp.alpha = get_float("alpha", 0.99)

    cfg.optim.by_optimizer[opt] = hp

    msg = (
        f"Loaded HPs for {opt.upper()} on {cfg.dataset_name}: "
        f"lr={hp.lr}, wd={hp.weight_decay}"
    )
    if opt in ("sgd", "rmsprop"):
        msg += f", momentum={hp.momentum}"
    if opt == "rmsprop":
        msg += f", alpha={hp.alpha}"

    if bs is not None:
        msg += f" | batch_size={cfg.system.batch_size}"
    if do is not None:
        msg += f" | dropout={cfg.model.dropout}"

    print(msg)
