"""
Inference script — single image or random-sample visualization.

Usage:
    # Visualize 2 random cats + 2 random dogs (default)
    python infer.py --checkpoint checkpoints/best.pth

    # Single-image mode
    python infer.py --checkpoint checkpoints/best.pth --image /path/to/cat.jpg

    # Custom sample count / output path
    python infer.py --checkpoint checkpoints/best.pth --n 3 --out logs/preview.png
"""

import argparse
import logging
import random
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
from PIL import Image

from models.resnet18 import load_checkpoint
from utils import get_transforms

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

CLASS_NAMES = ["Cat", "Dog"]
# Colours used for correct / wrong prediction borders
_CORRECT_COLOR = "#2ecc71"   # green
_WRONG_COLOR = "#e74c3c"     # red


# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------

def predict(model: torch.nn.Module, image_path: str | Path, device: torch.device) -> dict:
    """
    Run inference on a single image.

    Returns:
        dict with keys: class_name, class_idx, confidence, probabilities, path
    """
    transform = get_transforms("test")
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0)

    class_idx = probs.argmax().item()
    return {
        "path": Path(image_path),
        "class_name": CLASS_NAMES[class_idx],
        "class_idx": class_idx,
        "confidence": probs[class_idx].item(),
        "probabilities": {name: probs[i].item() for i, name in enumerate(CLASS_NAMES)},
    }


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_images(data_root: Path, n_per_class: int, seed: int) -> list[tuple[Path, str]]:
    """
    Randomly pick `n_per_class` images from each of Cat/ and Dog/.

    Returns:
        List of (image_path, true_class_name) tuples.
    """
    rng = random.Random(seed)
    samples = []
    for class_name in CLASS_NAMES:
        class_dir = data_root / class_name
        candidates = [
            p for p in class_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        chosen = rng.sample(candidates, min(n_per_class, len(candidates)))
        samples.extend((p, class_name) for p in chosen)
    return samples


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize(results: list[dict], true_labels: list[str], out_path: Path | None):
    """
    Draw a 2-row grid: top row = Cat samples, bottom row = Dog samples.
    Border colour: green = correct, red = wrong.
    Bar chart below each image shows Cat/Dog confidence.
    """
    n = len(results) // 2          # samples per class
    fig, axes = plt.subplots(
        nrows=2, ncols=n,
        figsize=(4 * n, 5),
        gridspec_kw={"hspace": 0.55, "wspace": 0.35},
    )
    if n == 1:
        axes = axes.reshape(2, 1)

    bar_colors = ["#3498db", "#e67e22"]   # Cat=blue, Dog=orange

    for idx, (result, true_label) in enumerate(zip(results, true_labels)):
        row, col = divmod(idx, n)
        ax = axes[row, col]

        img = Image.open(result["path"]).convert("RGB")
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])

        # Border colour encodes correctness
        correct = result["class_name"] == true_label
        border_color = _CORRECT_COLOR if correct else _WRONG_COLOR
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)

        pred = result["class_name"]
        conf = result["confidence"] * 100
        status = "✓" if correct else "✗"
        ax.set_title(
            f"{status} Pred: {pred} ({conf:.1f}%)\nTrue: {true_label}",
            fontsize=9,
            color=border_color,
            pad=4,
        )

        # Inset bar chart for class probabilities
        # Use numeric x positions to avoid categorical/numeric unit conflict
        probs = list(result["probabilities"].values())
        x_pos = [0, 1]
        ax_bar = ax.inset_axes([0.0, -0.30, 1.0, 0.22])
        bars = ax_bar.bar(x_pos, probs, color=bar_colors, edgecolor="white", linewidth=0.5)
        ax_bar.set_xlim(-0.5, 1.5)
        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(CLASS_NAMES, fontsize=7)
        ax_bar.set_ylim(0, 1)
        ax_bar.set_yticks([0, 0.5, 1.0])
        ax_bar.tick_params(labelsize=7)
        ax_bar.yaxis.set_tick_params(width=0.5)
        for bar, prob in zip(bars, probs):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                min(prob + 0.04, 0.92),
                f"{prob*100:.1f}%",
                ha="center", va="bottom", fontsize=7,
            )

    # Legend
    correct_patch = mpatches.Patch(color=_CORRECT_COLOR, label="Correct")
    wrong_patch = mpatches.Patch(color=_WRONG_COLOR, label="Wrong")
    fig.legend(
        handles=[correct_patch, wrong_patch],
        loc="upper right",
        fontsize=9,
        framealpha=0.8,
    )
    fig.suptitle("ResNet-18 Cat/Dog Inference", fontsize=13, fontweight="bold", y=1.01)

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        log.info(f"Visualization saved → {out_path}")
    else:
        plt.show()

    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Cat/Dog inference & visualization")
    parser.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--data_root", default="./PetImages", type=Path,
                        help="Root of PetImages/ (used in random-sample mode)")
    parser.add_argument("--image", default=None, type=Path,
                        help="Single image path (skips random sampling)")
    parser.add_argument("--n", default=2, type=int,
                        help="Images to sample per class (random mode, default=2)")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--out", default=None, type=Path,
                        help="Save figure to this path instead of showing it")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    log.info(f"Device: {device}")

    model, meta = load_checkpoint(args.checkpoint, device)
    log.info(f"Loaded: epoch={meta.get('epoch', '?')}  best_val_acc={meta.get('best_val_acc', '?'):.4f}")

    # ── Single-image mode ──────────────────────────────────────────────────
    if args.image is not None:
        if not args.image.exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        result = predict(model, args.image, device)
        print(f"\n{'─'*40}")
        print(f"  Image      : {args.image.name}")
        print(f"  Prediction : {result['class_name']}")
        print(f"  Confidence : {result['confidence']*100:.2f}%")
        for cls, prob in result["probabilities"].items():
            bar = "█" * int(prob * 30)
            print(f"    {cls:4s}  {prob*100:5.2f}%  {bar}")
        print(f"{'─'*40}\n")
        return result

    # ── Random-sample + visualize mode ────────────────────────────────────
    samples = sample_images(args.data_root, args.n, args.seed)
    log.info(f"Sampled {len(samples)} images ({args.n} per class), running inference...")

    results, true_labels = [], []
    for img_path, true_label in samples:
        result = predict(model, img_path, device)
        results.append(result)
        true_labels.append(true_label)
        correct = "✓" if result["class_name"] == true_label else "✗"
        log.info(
            f"  {correct} {img_path.name:30s}  "
            f"true={true_label:3s}  pred={result['class_name']:3s}  "
            f"conf={result['confidence']*100:.1f}%"
        )

    out_path = args.out or Path("logs/infer_preview.png")
    visualize(results, true_labels, out_path)


if __name__ == "__main__":
    main()
