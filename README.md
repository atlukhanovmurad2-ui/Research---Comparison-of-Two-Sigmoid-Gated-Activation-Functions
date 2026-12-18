# Comparison of Two Sigmoid-Gated Activation Functions

A comparative study of two sigmoid-gated activation functions in deep residual networks, focusing on classification performance, convergence, generalization, gradient propagation, and computational efficiency.

## Overview

The primary objective of this study is to compare two sigmoid-gated activation functions:

- Sigmoid-gated Tanh: σ(x) · tanh(x)
- Sigmoid-gated Erf: σ(x) · erf(x)

Three conventional activation functions are included as reference baselines:

- ReLU
- Tanh
- Sigmoid

Experiments are conducted using ResNet-20 and ResNet-56 on CIFAR-10 and CIFAR-100 under identical training configurations.

The experimental design consists of two datasets, two architectures, five activation functions, and three independent experimental seeds, resulting in 60 completed training and test evaluation runs.

## Installation

Clone the repository:

```bash
git clone https://github.com/atlukhanovmurad2-ui/Research---Comparison-of-Two-Sigmoid-Gated-Activation-Functions.git

cd Research---Comparison-of-Two-Sigmoid-Gated-Activation-Functions
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install the pinned dependencies:

```bash
pip install -r requirements.txt
```

The experimental environment uses PyTorch 2.11.0 and Torchvision 0.26.0 with CUDA 12.8.

GPU training requires a compatible NVIDIA GPU and driver. Analysis of the stored experimental metrics does not require GPU access.

## Reproducing the Main Results

After installing the dependencies, reproduce the reported experimental statistics, tables, and figures from the tracked experiment logs with a single command:

```bash
python -m src.analyze
```

The repository includes logged metrics from all 60 completed experiments in `results/runs/`.

Aggregated statistics, tables, and figures are generated in `results/analysis/`.

No model retraining or dataset download is required to reproduce the analysis from the stored metrics.

Model checkpoints are excluded from version control to reduce repository size. To reproduce the experiments from scratch, follow the Training, SLURM, and Test Set Evaluation sections below.

## Datasets

The experiments use [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html).

Both datasets are automatically downloaded through `torchvision` when training is launched. No manual download is required.

Each dataset is divided into:

| Split | Samples |
|---|---:|
| Training | 45,000 |
| Validation | 5,000 |
| Test | 10,000 |

The training and validation subsets are generated using stratified sampling with a fixed split seed of 42.

The official test sets are held out from training and model selection.

## Training

Run an individual experiment:

```bash
python -m src.train --dataset cifar100 --architecture resnet56 --activation gated_tanh --seed 42 --device cuda
```

Available options:

| Parameter | Options |
|---|---|
| Dataset | `cifar10`, `cifar100` |
| Architecture | `resnet20`, `resnet56` |
| Activation | `relu`, `gated_tanh`, `gated_erf`, `tanh`, `sigmoid` |
| Experimental seed | `42`, `123`, `2026` |
| Device | `auto`, `cpu`, `cuda` |

Append `--resume` to continue an interrupted experiment using the same configuration and an available checkpoint.

## SLURM

Generate the experiment manifest:

```bash
mkdir -p logs
python scripts/make_manifest.py --seeds 42 123 2026
```

The generated `experiments.tsv` contains all 60 experimental configurations.

### Automated Submission

Submit all experiments automatically:

```bash
bash scripts/submit_all.sh
```

By default, submission starts from experiment index 0. Experiments are submitted in sequential batches of up to eight jobs.

To start submission from a specific experiment index:

```bash
bash scripts/submit_all.sh 24
```

### Manual Submission

Submit an individual experiment:

```bash
sbatch scripts/train.sh experiments.tsv 0
```

Submit a batch of experiments:

```bash
sbatch --array=0-7%1 scripts/train.sh experiments.tsv
```

Monitor jobs:

```bash
squeue -u "$USER"
```

Inspect completed jobs:

```bash
sacct
```

The supplied SLURM configuration targets an NVIDIA A100 GPU with a 20 GB MIG allocation and an eight-hour job limit.

Submission settings may be adjusted according to the available computing environment, GPU resources, and scheduling constraints.

## Test Set Evaluation

Evaluate the best validation-selected checkpoint on the held-out test dataset:

```bash
python -m src.evaluate results/runs/cifar100/resnet56/gated_tanh/seed_42 --device cuda
```

Alternatively, evaluate completed experiments through SLURM:

```bash
sbatch scripts/evaluate.sh
```

Test evaluation produces classification accuracy and cross-entropy loss. Results are stored in `test.json` for each experiment.

All 60 completed experiments were evaluated on their respective held-out test sets after training and configuration decisions were finalized.

Since model checkpoints are not tracked in the repository, repeating test evaluation requires retraining the corresponding models or obtaining their original checkpoints. Previously recorded test metrics are included in the repository.

## Experimental Configuration

| Hyperparameter | Value |
|---|---|
| Datasets | CIFAR-10, CIFAR-100 |
| Architectures | ResNet-20, ResNet-56 |
| Epochs | 100 |
| Batch size | 128 |
| Optimizer | SGD |
| Momentum | 0.9 |
| Weight decay | 1e-4 |
| Initial warm-up learning rate | 0.01 |
| Peak learning rate | 0.1 |
| Minimum learning rate | 1e-5 |
| Warm-up | 5 epochs |
| Learning rate scheduler | Cosine annealing |
| Loss function | Cross-entropy |
| Weight initialization | Kaiming normal |
| Precision | FP32 |
| Split seed | 42 |
| Experimental seeds | 42, 123, 2026 |
| Independent repetitions | 3 |
| Unique configurations | 20 |
| Total experimental runs | 60 |

Model selection is based on validation accuracy. No activation-specific hyperparameter tuning is performed.

## Evaluation Metrics

The experimental analysis considers:

- Training, validation, and test classification accuracy
- Cross-entropy loss
- Training and validation learning curves
- Convergence behaviour
- Generalization gap
- Layer-wise gradient norms
- Normalized gradient norms
- Training time
- GPU computation time measured using CUDA events

Experimental results are aggregated across seeds using the mean and sample standard deviation.

A partial component-wise ablation analysis is also conducted to investigate the contribution of sigmoid gating.

## Main Findings

The experimental results do not establish a consistent overall advantage of either sigmoid-gated Tanh or sigmoid-gated Erf across all evaluated configurations.

Replacing the nonlinear component influences classification performance, gradient dynamics, and computational efficiency. However, differences in gradient magnitude do not consistently translate into improved predictive performance.

The conclusions are limited to the evaluated datasets, architectures, and training configurations.

## Limitations and Future Work

The main limitations of the study include:

- Evaluation is restricted to CIFAR-10 and CIFAR-100.
- Only ResNet-20 and ResNet-56 are investigated.
- Each configuration is evaluated using three independent experimental seeds.
- Identical training hyperparameters are used without activation-specific optimization.
- Standalone Erf is not included, preventing a complete component-wise ablation of sigmoid-gated Erf.
- Computational measurements depend on the hardware and software environment.

Future work may extend the comparison to deeper residual networks, such as ResNet-110, additional datasets, larger numbers of experimental seeds, and more comprehensive ablation experiments.

## Project Structure

```text
.
├── configs/
├── scripts/
│   ├── make_manifest.py
│   ├── train.sh
│   ├── submit_all.sh
│   └── evaluate.sh
├── src/
│   ├── models/
│   ├── data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── metrics.py
│   ├── analyze.py
│   └── utils.py
├── tests/
├── results/
│   ├── runs/
│   └── analysis/
├── report/
│   └── report.pdf
├── presentation/
│   └── presentation.pdf
├── contribution_report.pdf
├── experiments.tsv
├── requirements.txt
├── .gitignore
└── README.md
```

## Experimental Outputs

Individual experiment outputs are stored in:

```text
results/runs/<dataset>/<architecture>/<activation>/seed_<seed>/
```

| File | Description | Tracked |
|---|---|---|
| `config.json` | Experiment configuration | Yes |
| `environment.json` | Environment and hardware metadata | Yes |
| `history.csv` | Epoch-wise training and validation metrics | Yes |
| `gradients.csv` | Layer-wise gradient measurements | Yes |
| `summary.json` | Training summary | Yes |
| `test.json` | Held-out test evaluation results | Yes |
| `best.pt` | Best validation-selected checkpoint | No |
| `last.pt` | Latest training checkpoint | No |

All logged experimental metrics are retained for transparency and reproducibility.

Aggregated tables and figures are generated in:

```text
results/analysis/
```

Datasets, virtual environments, temporary execution logs, and model checkpoints are excluded from version control.

## Testing

Run unit tests:

```bash
python -m unittest discover -s tests -v
```

Run a lightweight training test using synthetic data:

```bash
python -m src.train --synthetic --epochs 2 --batch-size 8 --device cpu
```

Synthetic and debug experiments are excluded from the reported research results.

## Research Documents

- [IEEE Research Paper](report/report.pdf)
- [Presentation Slides](presentation/presentation.pdf)
- [Contribution Report](contribution_report.pdf)

The research paper provides the theoretical background, methodology, experimental results, discussion, limitations, references, and AI-assistance disclosure.

## Final Research Version

The final research submission is identified by the Git tag `v1.0-final`.

To access the final submitted version:

```bash
git checkout v1.0-final
```

The tagged version contains the source code, pinned dependencies, experimental metrics, analysis, and research documents required to reproduce and assess the study.