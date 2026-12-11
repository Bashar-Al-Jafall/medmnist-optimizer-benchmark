import os
import pandas as pd
import math

DATASET = "organamnist"

INPUT_CSV = os.path.join("results", DATASET, "results_per_run.csv")

OUTPUT_DIR = "appendix"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, f"training_effort_summary_{DATASET}.csv")

FALLBACK_BATCH_SIZE = None  # e.g. 64


def _find_batch_col(columns):
    """Finds a matching batch size column based on possible name variants."""
    normalized = {c: c.strip().lower().replace(" ", "_") for c in columns}
    candidates = {"batch_size", "batchsize", "batch", "bs"}
    for orig, norm in normalized.items():
        if norm in candidates:
            return orig
    return None


def main():
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"results_per_run.csv not found: {os.path.abspath(INPUT_CSV)}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load the CSV and clean up the column names
    df = pd.read_csv(INPUT_CSV)
    df.columns = df.columns.str.strip()

    # Check that the required columns are present
    required = {"dataset", "optimizer", "seed", "epochs_run", "runtime_seconds"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in results_per_run.csv: {sorted(missing)}")

    # Detect the batch size column automatically or use the fallback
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

    # Normalize the relevant text columns
    df["dataset"] = df["dataset"].astype(str).str.strip().str.lower()
    df["optimizer"] = df["optimizer"].astype(str).str.strip()

    # Convert numeric columns
    for col in ["seed", "epochs_run", "runtime_seconds", "batch_size"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["seed", "epochs_run", "runtime_seconds", "batch_size"])

    # Filter to the selected dataset
    df = df[df["dataset"] == DATASET]

    # Check whether an optimizer has more than one batch size
    nunique_bs = df.groupby("optimizer")["batch_size"].nunique(dropna=True)
    if (nunique_bs > 1).any():
        offenders = nunique_bs[nunique_bs > 1].to_dict()
        print(f"Warning: multiple batch sizes found per optimizer: {offenders} "
              f"(the most frequent value is used).")

    def mode_int(s):
        """Returns the most frequent integer value."""
        s = s.dropna()
        if s.empty:
            return None
        m = s.mode()
        return int(m.iloc[0])

    # Compute means per optimizer
    summary = (
        df.groupby("optimizer", as_index=False)
          .agg(
              batch_size=("batch_size", mode_int),
              mean_epochs_run=("epochs_run", "mean"),
              mean_runtime_seconds=("runtime_seconds", "mean"),
          )
    )

    # Convert and round up values
    summary["epochs"] = summary["mean_epochs_run"].apply(lambda x: int(math.ceil(x)))
    summary["runtime_min"] = summary["mean_runtime_seconds"].apply(lambda x: int(math.ceil(x / 60.0)))

    summary = summary[["optimizer", "batch_size", "epochs", "runtime_min"]]

    # Use a fixed optimizer order where possible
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
