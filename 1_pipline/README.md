# MedMNIST LeNet-5 Benchmark

This project runs a benchmark with the CNN model **LeNet-5** on several **MedMNIST datasets**.  
Different optimizers are compared on the datasets:

- **BloodMNIST**
- **PathMNIST**
- **OrganAMNIST**

The goal is to compare the performance of **SGD**, **Adam**, **RMSprop** and **AdamW** using several classification metrics.

---

## Contents

- [Project Description](#project-description)
- [Datasets](#datasets)
- [Model](#model)
- [Script Components](#script-components)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Metrics](#metrics)
- [Output](#output)
- [Notes](#notes)

---

## Project Description

The script `medmnist_lenet_multidata_fixed.py` runs a benchmark for medical image classification.  
It trains an adapted **LeNet-5** network on several MedMNIST datasets and repeats each experiment with several random initializations.

For each dataset and each optimizer, several training runs are performed.  
The results are then summarized as mean and standard deviation.

---

## Datasets

The script uses datasets from the **MedMNIST** collection:

- **BloodMNIST** – classification of blood cell images
- **PathMNIST** – histopathology image classification
- **OrganAMNIST** – classification of abdominal organ images

The datasets are downloaded automatically on the first run.

---

## Model

A classic **LeNet-5**-style convolutional neural network is used, adapted for:

- **3 input channels (RGB)**
- **image size 28×28**
- **a variable number of output classes**

### Architecture

- `Conv2d(in_channels, 6, kernel_size=5)`
- `AvgPool2d(2, 2)`
- `Conv2d(6, 16, kernel_size=5)`
- `AvgPool2d(2, 2)`
- `Linear(16*4*4, 120)`
- `Linear(120, 84)`
- `Linear(84, num_classes)`

**ReLU** is used as the activation function.

---

## Script Components

The script consists of the following main parts:

### 1. Configuration classes
Settings are managed centrally with `dataclass`:

- `SystemConfig`
- `TrainingConfig`
- `OptimizerConfig`
- `BenchmarkConfig`

### 2. Reproducibility
The function `seed_all(seed)` sets seeds for:

- Python
- NumPy
- PyTorch
- CUDA

In addition, the DataLoader workers are initialized deterministically.

### 3. Dataset loading
The function `get_medmnist_dataset(...)` automatically loads the requested MedMNIST datasets and creates:

- training split
- validation split
- test split

### 4. DataLoader creation
The function `make_loaders(...)` creates deterministic `DataLoader`s for training, validation and test.

### 5. Training
`train_one_epoch(...)` trains the model for one epoch.

### 6. Evaluation
`evaluate(...)` computes predictions and probabilities on the test set.

### 7. Metric computation
`compute_metrics(...)` computes several classification metrics.

### 8. Benchmark run
The function `run_benchmark(cfg)` runs the full benchmark across all datasets, seeds and optimizers.

---

## Requirements

Required:

- Python 3.9 or newer
- PyTorch
- torchvision
- numpy
- pandas
- scikit-learn
- tqdm
- medmnist

---

## Installation

Install the required packages with:

```bash
pip install torch torchvision numpy pandas scikit-learn tqdm medmnist
```

Alternatively, all packages of the repository can be installed with the `requirements.txt` in the main folder.

---

## Usage

From the main folder of the repository:

```bash
cd 1_pipline
python medmnist_lenet_multidata_fixed.py
```

If a GPU is available, it is used automatically; otherwise training runs on the CPU.

---

## Configuration

All settings are defined in the dataclasses at the top of the script. The default values are:

| Section | Parameter | Default |
|---|---|---|
| `SystemConfig` | `batch_size` | 64 |
| `SystemConfig` | `num_workers` | 2 |
| `TrainingConfig` | `epochs` | 60 |
| `TrainingConfig` | `k_runs` (runs per optimizer) | 5 |
| `OptimizerConfig` | SGD: learning rate / momentum | 0.01 / 0.9 |
| `OptimizerConfig` | RMSprop: learning rate | 0.001 |
| `OptimizerConfig` | Adam: learning rate | 0.001 |
| `OptimizerConfig` | AdamW: learning rate / weight decay | 0.001 / 0.01 |
| `BenchmarkConfig` | `datasets` | `organamnist`, `pathmnist`, `bloodmnist` |

Values can also be set from your own Python code, for example:

```python
from medmnist_lenet_multidata_fixed import BenchmarkConfig, run_benchmark

cfg = BenchmarkConfig(datasets=["bloodmnist"])
cfg.training.epochs = 30
run_benchmark(cfg)
```

---

## Metrics

After the last training epoch, each model is evaluated once on the test split:

- **Accuracy**
- **Balanced accuracy**
- **Macro precision**
- **Macro recall**
- **Macro F1 score**
- **Macro AUC-ROC** (one-vs-rest)

For each dataset and optimizer, the mean and standard deviation (sample, `ddof=1`) over all runs are computed. The mean runtime per run in seconds is also reported (training and test evaluation).

---

## Output

During training, a progress bar shows the epochs per dataset.  
After each dataset, a table is printed to the console:

```
Optimizer  | Accuracy           | BalancedAcc        | Precision          | Recall             | F1-Score           | AUC                | Time (s)
SGD        | 0.xxxx ± 0.xxxx    | ...
```

The results are only printed to the console and are not saved to a file. `run_benchmark(cfg)` also returns them as a list.

---

## Notes

- **Fixed number of epochs:** Each run trains for exactly 60 epochs, without early stopping. The validation split is loaded but not used during training.
- **Seeds:** For each dataset, 5 seeds are drawn at random from the range 0 to 10 at startup and printed to the console. Each individual run is initialized deterministically with `seed_all(seed)`. To get the same seeds on every start, set the `SEEDS` list to fixed values in the code.
- **Labels with batch_size = 1:** Labels are reshaped with `view(-1)`, so they also work for batches with a single image.
- **Grayscale images:** OrganAMNIST is expanded to three channels with `as_rgb=True`, so all datasets use the same model.
- **Role in the thesis:** This benchmark is the baseline. The main results with ResNet-18 and tuned hyperparameters are described in the README of the main folder.
