# Optimizer Comparison for Medical Image Classification with ResNet-18 (MedMNIST)

Code and results of my bachelor's thesis in Medical Informatics at OTH Regensburg (Germany, 2026).

This repository compares five optimizers (**SGD, Adam, AdamW, RMSprop, Adagrad**) for training a ResNet-18 on three medical image datasets from MedMNIST. Each optimizer gets its own hyperparameters tuned with Optuna and is then trained in five independent runs and evaluated on the test set. That adds up to 75 runs (3 datasets × 5 optimizers × 5 seeds).

## Results at a Glance

Test accuracy, mean ± standard deviation over 5 runs:

| Optimizer | BloodMNIST | OrganAMNIST | PathMNIST |
|---|---|---|---|
| SGD | 93.8 ± 0.5 % | 92.4 ± 0.3 % | 86.5 ± 0.9 % |
| Adam | **96.1 ± 0.1 %** | 94.0 ± 0.4 % | 90.2 ± 1.0 % |
| AdamW | 95.9 ± 0.2 % | 94.1 ± 0.1 % | 90.5 ± 0.7 % |
| RMSprop | 96.0 ± 0.3 % | **94.2 ± 0.2 %** | **90.9 ± 0.6 %** |
| Adagrad | 95.7 ± 0.3 % | 93.1 ± 0.3 % | 85.9 ± 3.8 % |

- Adam, AdamW and RMSprop are close to each other on every dataset (at most 0.8 percentage points apart).
- SGD and Adagrad take the last two places on all three datasets.
- Adagrad varies the most between runs on PathMNIST (± 3.8 percentage points).

More metrics are listed under [Detailed Results](#detailed-results).

## Repository Structure

| Folder | Contents |
|---|---|
| `1_pipline/` | Baseline: LeNet-5 benchmark with fixed hyperparameters (separate README in the folder) |
| `1_select_HP_ResNET18/` | Hyperparameter search with Optuna, one notebook per dataset |
| `2_ResNET18_BloodMNIST/` | Final training and evaluation for BloodMNIST |
| `3_ResNET18_organAMNIST/` | Final training and evaluation for OrganAMNIST |
| `4_ResNet18_PathMNIST/` | Final training and evaluation for PathMNIST |

The three training folders share the same structure:

| File / folder | Contents |
|---|---|
| `config.py` | Configuration and loading of the hyperparameters from the CSV file |
| `data.py` | Loading the dataset and creating the DataLoaders |
| `model.py` | ResNet-18 adapted to 28 × 28 pixel images |
| `training.py` | Training, evaluation, metrics and early stopping |
| `run_*.py` | Runs all 25 runs for the dataset |
| `optuna_best_params_<dataset>.csv` | The hyperparameters used for training |
| `results/<dataset>/` | Results per run, summary, per-epoch logs and confusion matrix per run (CSV) |
| `plots_learning_curves/` | Learning curves per optimizer and a comparison of all optimizers |
| `plots_confusion_matrices/` | Confusion matrices per optimizer (absolute and row-normalized in percent) |
| `appendix/` | Training effort per optimizer (batch size, epochs, runtime) |
| `plot_*.py`, `make_training_effort_summary.py` | Scripts for the figures and the effort table |

## Datasets

| Dataset | Image type | Classes | Images (train / val / test) |
|---|---|---|---|
| BloodMNIST | Blood cells, microscopy | 8 | 11,959 / 1,712 / 3,421 |
| OrganAMNIST | Abdominal CT, axial slices | 11 | 34,561 / 6,491 / 17,778 |
| PathMNIST | Colorectal histology | 9 | 89,996 / 10,004 / 7,180 |

All images are 28 × 28 pixels. OrganAMNIST is grayscale and is expanded to three channels. The official MedMNIST splits are used. The data is not included in this repository; it is downloaded automatically on the first run (to `~/.medmnist`).

<details>
<summary>Class names (the confusion matrix axes show the class numbers)</summary>

**BloodMNIST:** 0 basophil, 1 eosinophil, 2 erythroblast, 3 immature granulocytes, 4 lymphocyte, 5 monocyte, 6 neutrophil, 7 platelet

**OrganAMNIST:** 0 bladder, 1 femur-left, 2 femur-right, 3 heart, 4 kidney-left, 5 kidney-right, 6 liver, 7 lung-left, 8 lung-right, 9 pancreas, 10 spleen

**PathMNIST:** 0 adipose, 1 background, 2 debris, 3 lymphocytes, 4 mucus, 5 smooth muscle, 6 normal colon mucosa, 7 cancer-associated stroma, 8 colorectal adenocarcinoma epithelium

</details>

## Method

### Model

ResNet-18 from torchvision without pretrained weights, adapted to small images: first convolution 3 × 3 with stride 1, max pooling removed, output layer with the number of classes of the dataset and optional dropout in front of it. Images are normalized per channel to the range −1 to 1. No data augmentation is used.

### Baseline: LeNet-5 (`1_pipline/`)

Benchmark with LeNet-5 and fixed hyperparameters for SGD, Adam, RMSprop and AdamW on the same three datasets. Details are in the [README of the folder](1_pipline/README.md).

### Step 1: Hyperparameter search (`1_select_HP_ResNET18/`)

For each dataset and each optimizer, the search runs in two phases:

1. **Preselection:** 50 Optuna trials with at most 30 epochs each (TPE sampler, median pruning after a warm-up of 15 epochs). The score is the mean validation accuracy over the last 5 epochs.
2. **Confirmation:** The best 20 % of the completed trials are retrained for 100 epochs. The best configuration is saved as `optuna_best_params_<dataset>.csv`.

Search space: batch size (32, 64, 128), dropout (0 to 0.4), learning rate and weight decay (log scale, ranges per optimizer), momentum (SGD, RMSprop) and alpha (RMSprop). Trials are scored on the validation set only; the test set is not used in the search. The search runs without a learning rate scheduler, without gradient clipping and without early stopping.

`ResNET18_medMNIST.py` contains the functions shared by the notebooks (data, model, training, metrics) and also a separate comparison run with fixed hyperparameters.

### Step 2: Final training (`2_…`, `3_…`, `4_…`)

- Hyperparameters from `optuna_best_params_<dataset>.csv` in the respective folder
- 5 runs per optimizer with the seeds 3, 14, 35, 81 and 94 (drawn with seed 42)
- At most 100 epochs, cross-entropy loss, gradient clipping (max norm 0.5)
- Learning rate scheduler `ReduceLROnPlateau` on the validation loss (factor 0.5, patience 2 epochs, minimum 1e-6)
- Early stopping on the validation loss (patience 5 epochs, minimum improvement 0.001), at the earliest from epoch 20; the weights with the lowest validation loss from that point on are tested (see [Known Limitation](#known-limitation))
- One evaluation per run on the test set

**Metrics:** accuracy, balanced accuracy, macro precision, macro recall, macro F1 and macro AUC (one-vs-rest). The standard deviation is the sample standard deviation over the 5 runs.

## Detailed Results

Values in percent (AUC as a fraction), mean ± standard deviation over 5 runs. Batch size and dropout come from the hyperparameter search.

### BloodMNIST

| Optimizer | Accuracy | Balanced accuracy | Macro F1 | Macro AUC | Batch size | Dropout |
|---|---|---|---|---|---|---|
| SGD | 93.8 ± 0.5 | 92.6 ± 0.4 | 92.9 ± 0.5 | 0.995 | 128 | 0.05 |
| Adam | **96.1 ± 0.1** | 95.8 ± 0.1 | 95.7 ± 0.1 | 0.998 | 32 | 0.35 |
| AdamW | 95.9 ± 0.2 | 95.4 ± 0.3 | 95.6 ± 0.2 | 0.998 | 64 | 0.15 |
| RMSprop | 96.0 ± 0.3 | 95.5 ± 0.4 | 95.7 ± 0.3 | 0.997 | 64 | 0.35 |
| Adagrad | 95.7 ± 0.3 | 95.1 ± 0.4 | 95.3 ± 0.4 | 0.997 | 64 | 0.05 |

### OrganAMNIST

| Optimizer | Accuracy | Balanced accuracy | Macro F1 | Macro AUC | Batch size | Dropout |
|---|---|---|---|---|---|---|
| SGD | 92.4 ± 0.3 | 91.8 ± 0.4 | 92.1 ± 0.4 | 0.996 | 32 | 0.05 |
| Adam | 94.0 ± 0.4 | 93.2 ± 0.3 | 93.5 ± 0.4 | 0.998 | 64 | 0.1 |
| AdamW | 94.1 ± 0.1 | 93.4 ± 0.3 | 93.7 ± 0.2 | 0.998 | 32 | 0 |
| RMSprop | **94.2 ± 0.2** | 93.6 ± 0.2 | 93.9 ± 0.2 | 0.997 | 32 | 0.2 |
| Adagrad | 93.1 ± 0.3 | 92.5 ± 0.4 | 92.8 ± 0.3 | 0.996 | 32 | 0 |

### PathMNIST

| Optimizer | Accuracy | Balanced accuracy | Macro F1 | Macro AUC | Batch size | Dropout |
|---|---|---|---|---|---|---|
| SGD | 86.5 ± 0.9 | 82.7 ± 0.5 | 81.9 ± 0.7 | 0.975 | 64 | 0.25 |
| Adam | 90.2 ± 1.0 | 87.6 ± 1.0 | 87.2 ± 1.3 | 0.985 | 64 | 0.25 |
| AdamW | 90.5 ± 0.7 | 87.5 ± 0.9 | 87.3 ± 0.9 | 0.987 | 64 | 0.25 |
| RMSprop | **90.9 ± 0.6** | 87.9 ± 0.9 | 87.7 ± 0.9 | 0.988 | 32 | 0.25 |
| Adagrad | 85.9 ± 3.8 | 82.2 ± 4.8 | 81.6 ± 4.6 | 0.976 | 32 | 0 |

The raw data of all runs is in `results/<dataset>/results_per_run.csv`.

## Notes on Interpretation

- **PathMNIST:** During the hyperparameter search, the validation accuracy was about 98 %; on the test set it was 86 to 91 %. An important reason is how the dataset is built: training and validation images come from NCT-CRC-HE-100K, while the test set (CRC-VAL-HE-7K) comes from a different clinical center. The hardest class is class 7 (cancer-associated stroma) with a recall of about 39 to 50 %; it is often confused with debris (2) and smooth muscle (5).
- **Learning curves:** The curves show the mean over the runs. Because early stopping ends the runs at different epochs, the last epochs of a curve are based on fewer runs.
- **Confusion matrices:** The absolute matrices are summed over all 5 runs, so the counts add up to five times the test set size. The normalized matrices show row-wise percentages (per-class recall on the diagonal).
- **Reproducibility:** Seeds and cuDNN settings are fixed. Because float32 matrix multiplications run at reduced precision (`set_float32_matmul_precision("medium")`), small deviations are possible on other hardware. The Optuna sampler has no fixed seed, so a new search will produce different hyperparameters. To reproduce the results above, use the CSV files in the training folders.

## Known Limitation

In the final training, early stopping only starts tracking the best weights from epoch 20. The reason is this condition in the `run_*.py` scripts:

```python
if used_epochs >= min_epochs and stopper.early_stop(val_loss, model.state_dict()):
```

Before epoch 20 the left-hand side is false, so `stopper.early_stop(...)` is never called. An earlier minimum of the validation loss is therefore not saved. In 54 of the 75 runs this minimum occurred before epoch 20. In those runs, the best weights from epoch 20 onwards were tested; their validation loss was on average 1 to 21 % higher, depending on dataset and optimizer. Adam and AdamW are affected the most, SGD hardly at all.

The results are measured correctly, but are likely somewhat too low for Adam and AdamW. The main findings (SGD and Adagrad in the last places, Adam, AdamW and RMSprop close together) are expected to stay the same.

The code is intentionally left unchanged so that it matches the stored results and the thesis. The fix would be to call `stopper.early_stop(...)` in every epoch and to make only the stopping decision depend on `min_epochs`:

```python
should_stop = stopper.early_stop(val_loss, model.state_dict())
if used_epochs >= min_epochs and should_stop:
    break
```

## Running the Code

All experiments were run on a GPU server at OTH Regensburg (NVIDIA RTX 6000 Ada, Python 3.10). A GPU is recommended. For the GPU version of PyTorch, first run the matching command from [pytorch.org](https://pytorch.org/get-started/locally/), then:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The scripts use relative paths and are therefore started from inside their folder.

**LeNet-5 baseline (optional):**

```bash
cd 1_pipline
python medmnist_lenet_multidata_fixed.py
```

**Hyperparameter search:** Open and run the notebooks in `1_select_HP_ResNET18/` with Jupyter. They write `optuna_best_params_<dataset>.csv` to the same folder. To train with new values, copy the file into the matching training folder.

**Final training and evaluation**, for example for BloodMNIST:

```bash
cd 2_ResNET18_BloodMNIST
python run_bloodMnist.py
python plot_learning_curves.py
python plot_confusion_matrices.py
python make_training_effort_summary.py
```

| Folder | Training | Learning curves | Confusion matrices |
|---|---|---|---|
| `2_ResNET18_BloodMNIST/` | `run_bloodMnist.py` | `plot_learning_curves.py` | `plot_confusion_matrices.py` |
| `3_ResNET18_organAMNIST/` | `run_organamnist.py` | `plot_learning_curves_organamnist.py` | `plot_confusion_matrices_organamnist.py` |
| `4_ResNet18_PathMNIST/` | `run_pathmnist.py` | `plot_learning_curves.py` | `plot_confusion_matrices.py` |

Pure training time of the final training on this GPU (25 runs per dataset): BloodMNIST about 0.7 hours, OrganAMNIST about 2.3 hours, PathMNIST about 4.4 hours.

## Data and Citation

The datasets come from MedMNIST and are licensed there under CC BY 4.0. They are not intended for clinical use. If you use them, please cite MedMNIST:

- Jiancheng Yang, Rui Shi, Donglai Wei, Zequan Liu, Lin Zhao, Bilian Ke, Hanspeter Pfister, Bingbing Ni: *MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data, 2023. [doi:10.1038/s41597-022-01721-8](https://doi.org/10.1038/s41597-022-01721-8)
- Jiancheng Yang, Rui Shi, Bingbing Ni: *MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis.* IEEE 18th International Symposium on Biomedical Imaging (ISBI), 2021.

## License

The code is licensed under the MIT License, see [LICENSE](LICENSE).

## Author

Bashar Al Jafall · [LinkedIn](https://www.linkedin.com/in/bashar-aljafall)
