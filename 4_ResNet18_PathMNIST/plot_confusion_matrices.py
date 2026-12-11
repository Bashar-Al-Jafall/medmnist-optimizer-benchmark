import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATASET_NAME = "pathmnist"
INPUT_DIR = os.path.join("results", DATASET_NAME)
OUTPUT_DIR = os.path.join("plots_confusion_matrices", DATASET_NAME)

FILENAME_REGEX = r"^confusion_(?P<dataset>.+?)_(?P<optimizer>.+?)_seed(?P<seed>\d+)\.csv$"

SAVE_NORMALIZED = True
NORMALIZED_AS_PERCENT = True

DPI = 300
CM_FIGSIZE = (8, 7)


def find_confusion_files(input_dir: str):
    """Searches the input folder for matching confusion matrix files."""
    files = []
    pattern = re.compile(FILENAME_REGEX)

    if not os.path.exists(input_dir):
        return files

    for fname in os.listdir(input_dir):
        if not fname.lower().endswith(".csv"):
            continue

        m = pattern.match(fname)
        if not m:
            continue

        info = m.groupdict()
        files.append(
            {
                "path": os.path.join(input_dir, fname),
                "dataset": info["dataset"].strip().lower(),
                "optimizer": info["optimizer"].strip(),
                "seed": int(info["seed"]),
                "fname": fname,
            }
        )

    return files


def load_confusion_csv(csv_path: str) -> np.ndarray:
    """Loads a confusion matrix from a CSV file."""
    df = pd.read_csv(csv_path, header=None)
    cm = df.values

    # Handles the case of an additional index column
    if cm.ndim == 2 and cm.shape[1] == cm.shape[0] + 1:
        df = pd.read_csv(csv_path, header=None, index_col=0)
        cm = df.values

    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"Confusion matrix must be square, got shape {cm.shape} from {csv_path}")

    try:
        cm = cm.astype(int)
    except Exception as e:
        raise ValueError(f"Non-numeric values in {csv_path}") from e

    return cm


def normalize_rows(cm: np.ndarray) -> np.ndarray:
    """Normalizes the confusion matrix row by row."""
    cm = cm.astype(float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return cm / row_sums


def plot_cm(cm: np.ndarray, out_path: str, is_normalized: bool = False):
    """Creates and saves a plot of the confusion matrix."""
    num_classes = cm.shape[0]
    labels = list(range(num_classes))

    fig, ax = plt.subplots(figsize=CM_FIGSIZE)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    max_val = float(np.max(cm)) if cm.size else 1.0
    thresh = max_val / 2.0 if max_val > 0 else 0.5

    for i in range(num_classes):
        for j in range(num_classes):
            v = cm[i, j]

            if is_normalized:
                txt = f"{v:.1f}%" if NORMALIZED_AS_PERCENT else f"{v:.3f}"
            else:
                txt = str(int(v))

            ax.text(
                j, i, txt,
                ha="center", va="center",
                color="white" if v > thresh else "black",
                fontsize=8
            )

    # Fixed margins keep the layout of all exported images consistent
    fig.subplots_adjust(left=0.14, right=0.88, bottom=0.18, top=0.98)

    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def main():
    """Aggregates confusion matrices per optimizer and saves the resulting plots."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    files = find_confusion_files(INPUT_DIR)

    if not files:
        print(f"No confusion CSV files found in {INPUT_DIR}")
        return

    files = [f for f in files if f["dataset"] == DATASET_NAME.lower()]

    grouped = defaultdict(list)
    for f in files:
        grouped[(f["dataset"], f["optimizer"])].append(f)

    print(f"Found groups (dataset, optimizer): {len(grouped)}")

    for (dataset, optimizer), group_files in grouped.items():
        group_files = sorted(group_files, key=lambda x: x["seed"])

        cms = []
        for f in group_files:
            cm = load_confusion_csv(f["path"])
            cms.append(cm)

        cm_sum = np.sum(cms, axis=0)

        out_name = f"confusion_{dataset}_{optimizer}_aggregated_counts.png"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        plot_cm(cm_sum, out_path, is_normalized=False)
        print(f"Saved: {out_path}  (seeds: {len(group_files)})")

        if SAVE_NORMALIZED:
            cm_norm = normalize_rows(cm_sum)

            if NORMALIZED_AS_PERCENT:
                cm_norm = cm_norm * 100.0

            out_name_n = f"confusion_{dataset}_{optimizer}_aggregated_normalized.png"
            out_path_n = os.path.join(OUTPUT_DIR, out_name_n)
            plot_cm(cm_norm, out_path_n, is_normalized=True)
            print(f"Saved: {out_path_n}")


if __name__ == "__main__":
    main()
