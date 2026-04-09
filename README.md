# ResNet-18 Cat/Dog Classifier

Binary image classifier (Cat vs Dog) built on a fine-tuned ResNet-18, trained on the [Microsoft PetImages](https://www.microsoft.com/en-us/download/details.aspx?id=54765) dataset.

## Project Structure

```
ResNet-18-CatDog-Cls/
├── PetImages/            # Raw dataset (not tracked by git)
│   ├── Cat/              # ~12,500 cat images
│   └── Dog/              # ~12,500 dog images
├── splits/               # Generated CSV splits (not tracked by git)
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── configs/
│   └── config.yaml       # All hyperparameters
├── data/
│   └── dataset.py        # CatDogDataset (reads from CSV)
├── models/
│   └── resnet18.py       # Model definition & checkpoint loader
├── utils/
│   └── transforms.py     # Augmentation pipelines
├── checkpoints/          # Saved model weights (not tracked by git)
├── logs/                 # TensorBoard logs & eval outputs (not tracked by git)
├── prepare_data.py       # Step 1: validate images & create splits
├── train.py              # Step 2: training loop
├── evaluate.py           # Step 3: evaluate on test set
├── infer.py              # Step 4: inference & visualization
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Python ≥ 3.10 and PyTorch ≥ 2.0 are required.

## Usage

### Step 1 — Prepare Data

Scans `PetImages/`, filters corrupt images, and writes stratified 8:1:1 train/val/test splits to `splits/`.

```bash
python prepare_data.py
```

Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--data_root` | `./PetImages` | Root of the raw dataset |
| `--splits_dir` | `./splits` | Where to write the CSV files |
| `--train` | `0.8` | Train fraction |
| `--val` | `0.1` | Val fraction (remainder → test) |
| `--seed` | `42` | Random seed |

---

### Step 2 — Train

```bash
python train.py
```

Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--config` | `configs/config.yaml` | Config file path |
| `--resume` | — | Resume from a checkpoint (`checkpoints/last.pth`) |
| `--device` | auto | `cuda` or `cpu` |
| `--batch_size` | — | Overrides config value |
| `--epochs` | — | Overrides config value |
| `--lr` | — | Overrides config value |

Key training features:
- **Backbone**: ResNet-18 pre-trained on ImageNet, fine-tuned end-to-end
- **Optimizer**: AdamW with weight decay (bias & BatchNorm params excluded)
- **Scheduler**: Cosine annealing (or StepLR, configurable in `config.yaml`)
- **Early stopping**: stops when `val_acc` has not improved by `min_delta` for `patience` epochs
- **Checkpoints**: saves `best.pth`, `last.pth`, and the top-k epoch snapshots
- **TensorBoard**: run `tensorboard --logdir logs/` to monitor training

To resume interrupted training:

```bash
python train.py --resume checkpoints/last.pth
```

---

### Step 3 — Evaluate on Test Set

```bash
python evaluate.py --checkpoint checkpoints/best.pth
```

Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--splits_dir` | `./splits` | Directory containing `test.csv` |
| `--batch_size` | `64` | |
| `--device` | auto | |
| `--out_dir` | `./logs` | Where to save outputs |

Outputs:
- Console: Accuracy, ROC-AUC, per-class Precision / Recall / F1
- `logs/confusion_matrix.png`
- `logs/test_results.txt`

---

### Step 4 — Inference

**Random sample visualization** (default) — picks 2 random cats and 2 random dogs, runs inference, and saves a figure:

```bash
python infer.py --checkpoint checkpoints/best.pth
```

**Single image**:

```bash
python infer.py --checkpoint checkpoints/best.pth --image /path/to/image.jpg
```

Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--data_root` | `./PetImages` | Source for random sampling |
| `--n` | `2` | Images to sample per class |
| `--seed` | `42` | Random seed for sampling |
| `--out` | `logs/infer_preview.png` | Output figure path (random mode) |
| `--device` | auto | |

The visualization shows each image with a green (correct) or red (wrong) border, the predicted class and confidence, and a bar chart of Cat/Dog probabilities.

---

## Configuration

All hyperparameters live in `configs/config.yaml`. CLI arguments override config values when both are provided.

```yaml
train:
  batch_size: 128
  epochs: 20
  lr: 1.0e-3
  weight_decay: 1.0e-4
  lr_scheduler: cosine    # cosine | step

early_stopping:
  patience: 5
  min_delta: 1.0e-4
  monitor: val_acc        # val_acc | val_loss
```

## Results

| Metric | Value |
|---|---|
| Test Accuracy | — |
| ROC-AUC | — |

*(Fill in after running `evaluate.py`.)*
