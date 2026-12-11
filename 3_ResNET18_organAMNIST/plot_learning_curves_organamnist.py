import os
import pandas as pd
import matplotlib.pyplot as plt

DATASET_NAME = "organamnist"

EPOCH_LOGS_PATH = os.path.join("results", DATASET_NAME, "epoch_logs.csv")
OUTPUT_DIR = os.path.join("plots_learning_curves", DATASET_NAME)

FIGSIZE = (8, 6)
DPI = 300


def _os_safe(s: str) -> str:
    """Makes file names safe for the operating system."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s))


def main():
    if not os.path.exists(EPOCH_LOGS_PATH):
        raise FileNotFoundError(
            f"epoch_logs.csv not found at: {os.path.abspath(EPOCH_LOGS_PATH)}. "
            f"Please run the training script for {DATASET_NAME} first."
        )

    df = pd.read_csv(EPOCH_LOGS_PATH)
    df.columns = df.columns.str.strip()

    # Check that all required columns are present
    required_cols = {"dataset", "optimizer", "seed", "epoch", "train_loss", "val_loss"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in epoch_logs.csv: {sorted(missing)}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Normalize values for consistent filtering and grouping
    df["dataset"] = df["dataset"].astype(str).str.strip().str.lower()
    df["optimizer"] = df["optimizer"].astype(str).str.strip()

    df = df[df["dataset"] == DATASET_NAME.lower()]
    if df.empty:
        raise ValueError(
            f"No rows found for dataset='{DATASET_NAME}'. "
            f"Check spelling/case in epoch_logs.csv."
        )

    # Convert numeric columns and drop invalid rows
    for col in ["seed", "epoch", "train_loss", "val_loss"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["seed", "epoch", "train_loss", "val_loss"]).copy()

    df["seed"] = df["seed"].astype(int)
    df["epoch"] = df["epoch"].astype(int)

    optimizers = sorted(df["optimizer"].unique())
    print(f"Dataset: {DATASET_NAME.lower()}, Optimizers found: {optimizers}")

    for opt in optimizers:
        df_opt = df[df["optimizer"] == opt].copy()
        if df_opt.empty:
            continue

        # Aggregate train and val loss per epoch over all seeds
        agg = (
            df_opt.groupby("epoch")
            .agg(
                train_mean=("train_loss", "mean"),
                train_std=("train_loss", "std"),
                val_mean=("val_loss", "mean"),
                val_std=("val_loss", "std"),
                n=("seed", "nunique"),
            )
            .reset_index()
            .sort_values("epoch")
        )

        for c in ["train_std", "val_std"]:
            agg[c] = agg[c].fillna(0.0)

        fig, ax = plt.subplots(figsize=FIGSIZE)

        ax.plot(
            agg["epoch"],
            agg["train_mean"],
            linestyle="-",
            linewidth=2.0,
            label="Train (mean)",
        )
        ax.fill_between(
            agg["epoch"],
            agg["train_mean"] - agg["train_std"],
            agg["train_mean"] + agg["train_std"],
            alpha=0.20,
            label="Train (±1 std)",
        )

        ax.plot(
            agg["epoch"],
            agg["val_mean"],
            linestyle="--",
            linewidth=2.0,
            label="Val (mean)",
        )
        ax.fill_between(
            agg["epoch"],
            agg["val_mean"] - agg["val_std"],
            agg["val_mean"] + agg["val_std"],
            alpha=0.20,
            label="Val (±1 std)",
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)

        leg = ax.legend(fontsize=8)
        leg.set_title(None)

        fig.subplots_adjust(left=0.12, right=0.98, bottom=0.12, top=0.98)

        opt_safe = _os_safe(opt)
        filename = f"learning_curve_meanstd_{DATASET_NAME.lower()}_{opt_safe}.png"
        out_path = os.path.join(OUTPUT_DIR, filename)

        fig.savefig(out_path, dpi=DPI)
        plt.close(fig)

        print(f"Saved plot: {out_path}")

    fig, ax = plt.subplots(figsize=FIGSIZE)

    for opt in optimizers:
        df_opt = df[df["optimizer"] == opt].copy()
        if df_opt.empty:
            continue

        # Compute the mean validation loss per epoch
        agg = (
            df_opt.groupby("epoch")
            .agg(val_mean=("val_loss", "mean"))
            .reset_index()
            .sort_values("epoch")
        )

        ax.plot(
            agg["epoch"],
            agg["val_mean"],
            linewidth=2.0,
            label=f"{opt} (Val mean)",
        )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss (mean)")
    ax.grid(True, alpha=0.3)

    leg = ax.legend(fontsize=8)
    leg.set_title(None)

    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.12, top=0.98)

    combined_path = os.path.join(
        OUTPUT_DIR,
        f"learning_curve_val_mean_all_optimizers_{DATASET_NAME.lower()}.png",
    )
    fig.savefig(combined_path, dpi=DPI)
    plt.close(fig)

    print(f"Saved combined plot: {combined_path}")


if __name__ == "__main__":
    main()
