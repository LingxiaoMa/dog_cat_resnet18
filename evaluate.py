"""
Evaluate a trained model on the test split.

Usage:
    python evaluate.py --checkpoint checkpoints/best.pth
                       [--splits_dir ./splits]
                       [--batch_size 64]
                       [--device cuda]
                       [--out_dir ./logs]
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import CatDogDataset
from models.resnet18 import load_checkpoint
from utils import get_transforms

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

CLASS_NAMES = ["Cat", "Dog"]


@torch.no_grad()
def run_inference(model, loader, device):
    """Return (all_preds, all_probs, all_labels) as numpy arrays."""
    all_preds, all_probs, all_labels = [], [], []

    for imgs, labels in tqdm(loader, desc="Testing", unit="batch"):
        imgs = imgs.to(device)
        logits = model(imgs)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())

    return (
        np.concatenate(all_preds),
        np.concatenate(all_probs),
        np.concatenate(all_labels),
    )


def plot_confusion_matrix(cm: np.ndarray, out_path: Path):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (Test Set)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log.info(f"Confusion matrix saved → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--splits_dir", default="./splits", type=Path)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out_dir", default="./logs", type=Path)
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    log.info(f"Device: {device}")

    # Load model
    model, meta = load_checkpoint(args.checkpoint, device)
    log.info(f"Loaded checkpoint: epoch={meta.get('epoch', '?')}  best_val_acc={meta.get('best_val_acc', '?'):.4f}")

    # Dataset
    test_ds = CatDogDataset(args.splits_dir / "test.csv", transform=get_transforms("test"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    log.info(f"Test set: {len(test_ds)} samples")

    # Inference
    preds, probs, labels = run_inference(model, test_loader, device)

    # Metrics
    acc = accuracy_score(labels, preds)
    auc = roc_auc_score(labels, probs[:, 1])
    cm = confusion_matrix(labels, preds)
    report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4)

    log.info(f"\n{'='*50}")
    log.info(f"Test Accuracy : {acc:.4f}  ({int(acc * len(labels))}/{len(labels)})")
    log.info(f"Test ROC-AUC  : {auc:.4f}")
    log.info(f"\nConfusion Matrix:\n{cm}")
    log.info(f"\nClassification Report:\n{report}")
    log.info(f"{'='*50}")

    # Save outputs
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(cm, args.out_dir / "confusion_matrix.png")

    results_path = args.out_dir / "test_results.txt"
    with open(results_path, "w") as f:
        f.write(f"Checkpoint  : {args.checkpoint}\n")
        f.write(f"Test samples: {len(labels)}\n")
        f.write(f"Accuracy    : {acc:.4f}\n")
        f.write(f"ROC-AUC     : {auc:.4f}\n\n")
        f.write(f"Confusion Matrix:\n{cm}\n\n")
        f.write(f"Classification Report:\n{report}\n")
    log.info(f"Results saved → {results_path}")


if __name__ == "__main__":
    main()
