"""
Scan PetImages/, validate images, and write train/val/test CSV splits.

Usage:
    python prepare_data.py [--data_root ./PetImages] [--splits_dir ./splits]
                           [--seed 42] [--train 0.8] [--val 0.1]
"""

import argparse
import logging
import os
import random
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

CLASS_TO_IDX = {"Cat": 0, "Dog": 1}


def is_valid_image(path: Path) -> bool:
    """Return True if the file is a readable, non-corrupt JPEG/PNG."""
    try:
        with Image.open(path) as img:
            img.verify()  # fast structural check
        # verify() closes the file; re-open to decode a few pixels
        with Image.open(path) as img:
            img.convert("RGB")
        return True
    except Exception:
        return False


def collect_images(data_root: Path) -> list[dict]:
    """Walk data_root/{Cat,Dog}/ and collect valid image records."""
    records = []
    for class_name, label in CLASS_TO_IDX.items():
        class_dir = data_root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Expected directory not found: {class_dir}")

        files = [p for p in class_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        log.info(f"Checking {len(files)} files in {class_dir.name}/...")

        valid, corrupt = 0, 0
        for fpath in tqdm(files, desc=class_name, unit="img"):
            if is_valid_image(fpath):
                records.append({"path": str(fpath.resolve()), "label": label})
                valid += 1
            else:
                corrupt += 1
                log.debug(f"  Corrupt: {fpath.name}")

        log.info(f"  {class_name}: {valid} valid, {corrupt} corrupt/skipped")

    return records


def split_and_save(records: list[dict], splits_dir: Path, train_ratio: float, val_ratio: float, seed: int):
    """Stratified split and write CSV files."""
    df = pd.DataFrame(records)
    labels = df["label"]

    test_ratio = round(1.0 - train_ratio - val_ratio, 10)
    assert test_ratio > 0, "train + val ratios must be < 1.0"

    # First split off test set
    df_trainval, df_test = train_test_split(
        df, test_size=test_ratio, stratify=labels, random_state=seed
    )
    # Then split train/val from the remainder
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    df_train, df_val = train_test_split(
        df_trainval,
        test_size=val_ratio_adjusted,
        stratify=df_trainval["label"],
        random_state=seed,
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in [("train", df_train), ("val", df_val), ("test", df_test)]:
        out = splits_dir / f"{name}.csv"
        subset.reset_index(drop=True).to_csv(out, index=False)
        cats = (subset["label"] == 0).sum()
        dogs = (subset["label"] == 1).sum()
        log.info(f"  {name:5s}: {len(subset):6d} samples  (Cat={cats}, Dog={dogs})  → {out}")


def parse_args():
    p = argparse.ArgumentParser(description="Prepare cat/dog data splits")
    p.add_argument("--data_root", default="./PetImages", type=Path)
    p.add_argument("--splits_dir", default="./splits", type=Path)
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--train", default=0.8, type=float, help="Train fraction")
    p.add_argument("--val", default=0.1, type=float, help="Val fraction (remainder = test)")
    return p.parse_args()


def main():
    args = parse_args()
    log.info(f"Data root : {args.data_root.resolve()}")
    log.info(f"Split     : train={args.train}  val={args.val}  test={round(1-args.train-args.val, 2)}")

    records = collect_images(args.data_root)
    log.info(f"Total valid images: {len(records)}")

    split_and_save(records, args.splits_dir, args.train, args.val, args.seed)
    log.info("Done. Splits written to: %s", args.splits_dir)


if __name__ == "__main__":
    main()
