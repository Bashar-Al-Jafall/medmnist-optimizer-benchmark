import os
import math
import pandas as pd

DATASET = "pathmnist"
INPUT_CSV = os.path.join("results", DATASET, "results_per_run.csv")
OUTPUT_DIR = "appendix"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, f"training_effort_summary_{DATASET}.csv")

FALLBACK_BATCH_SIZE = None  # e.g. 64


def _find_batch_col(columns):
    """Finds a matching column for the batch size."""
    normalized = {c: c.strip().lower().replace(" ", "_") for c in columns}
    candidates = {"batch_size", "batchsize", "batch", "bs"}

    for orig, norm in normalized.items():
        if norm in candidates:
            return orig

    return None


def main():
    """Reads the run results and creates a summary per optimizer."""
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"results_per_run.csv not found: {os.path.abspath(INPUT_CSV)}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    df.columns = df.columns.str.strip()

    required = {"dataset", "optimizer", "seed", "epochs_run", "runtime_seconds"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns in results_per_run.csv: {sorted(missing)}")

    batch_col = _find_batch_col(df.columns)

    if batch_col is not None:
        df["batch_size"] = pd.to_numeric(df[batch_col], errors="coerce")
    else:
        if FALLBACK_BATCH_SIZE is None:
            raise ValueError(
                "No batch size column found in results_per_run.csv "
                "(expected e.g. 'batch_size', 'batch', 'bs'). "
                "Either add the column or set FALLBACK_BATCH_SIZE."
            )
        df["batch_size"] = FALLBACK_BATCH_SIZE

    df["dataset"] = df["dataset"].astype(str).str.strip().str.lower()
    df["optimizer"] = df["optimizer"].astype(str).str.strip()

    for col in ["seed", "epochs_run", "runtime_seconds", "batch_size"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["seed", "epochs_run", "runtime_seconds", "batch_size"])
    df = df[df["dataset"] == DATASET]

    # Checks whether an optimizer has more than one batch size
    nunique_bs = df.groupby("optimizer")["batch_size"].nunique(dropna=True)

    if (nunique_bs > 1).any():
        offenders = nunique_bs[nunique_bs > 1].to_dict()
        print(f"Warning: multiple batch sizes found per optimizer: {offenders} "
              f"(the most frequent value is used).")

    def mode_int(s):
        """Determines the most frequent integer value of a series."""
        s = s.dropna()
        if s.empty:
            return None
        m = s.mode()
        return int(m.iloc[0])

    summary = (
        df.groupby("optimizer", as_index=False)
          .agg(
              batch_size=("batch_size", mode_int),
              mean_epochs_run=("epochs_run", "mean"),
              mean_runtime_seconds=("runtime_seconds", "mean"),
          )
    )

    summary["epochs"] = summary["mean_epochs_run"].apply(lambda x: int(math.ceil(x)))
    summary["runtime_min"] = summary["mean_runtime_seconds"].apply(lambda x: int(math.ceil(x / 60.0)))

    summary = summary[["optimizer", "batch_size", "epochs", "runtime_min"]]

    order = ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad"]

    if set(summary["optimizer"]).issubset(set(order)):
        summary["optimizer"] = pd.Categorical(summary["optimizer"], categories=order, ordered=True)
        summary = summary.sort_values("optimizer")
    else:
        summary = summary.sort_values("optimizer")

    summary.to_csv(OUTPUT_CSV, index=False)

    print(f"Saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
