"""
Training script for ResNet-18 cat/dog classifier.

Usage:
    python train.py [--config configs/config.yaml] [--resume checkpoints/last.pth]
                    [--device cuda] [--batch_size 64] [--epochs 20]
"""

import argparse
import logging
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data import CatDogDataset
from models import build_model
from utils import get_transforms

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def merge_args(cfg: dict, args: argparse.Namespace) -> dict:
    """CLI args override config file values."""
    if args.batch_size:
        cfg["train"]["batch_size"] = args.batch_size
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.lr:
        cfg["train"]["lr"] = args.lr
    return cfg


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

class AverageMeter:
    """Track a running mean."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.sum = self.count = 0.0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    preds = outputs.argmax(dim=1)
    return (preds == targets).float().mean().item()


def save_checkpoint(state: dict, ckpt_dir: Path, is_best: bool, epoch: int):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"epoch_{epoch:03d}.pth"
    torch.save(state, path)
    if is_best:
        best_path = ckpt_dir / "best.pth"
        shutil.copy(path, best_path)
        log.info(f"  ** New best checkpoint saved → {best_path}")
    # Always keep a "last" pointer
    shutil.copy(path, ckpt_dir / "last.pth")


def purge_old_checkpoints(ckpt_dir: Path, keep: int):
    """Remove epoch_*.pth files beyond the top-k most recent."""
    epoch_ckpts = sorted(ckpt_dir.glob("epoch_*.pth"), key=lambda p: p.stat().st_mtime)
    for old in epoch_ckpts[:-keep]:
        old.unlink()


class EarlyStopping:
    """
    Stop training when a monitored metric stops improving.

    Args:
        patience:  epochs to wait after last improvement before stopping.
        min_delta: minimum change to qualify as an improvement.
        mode:      "max" for accuracy-style metrics, "min" for loss-style.
    """

    def __init__(self, patience: int, min_delta: float = 0.0, mode: str = "max"):
        if mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got '{mode}'")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = float("-inf") if mode == "max" else float("inf")
        self.wait = 0
        self.stopped = False

    def step(self, metric: float) -> bool:
        """Update internal state. Returns True if training should stop."""
        improved = (
            metric > self.best + self.min_delta
            if self.mode == "max"
            else metric < self.best - self.min_delta
        )
        if improved:
            self.best = metric
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped = True
        return self.stopped

    def state_dict(self) -> dict:
        return {"best": self.best, "wait": self.wait, "stopped": self.stopped}

    def load_state_dict(self, d: dict):
        self.best = d["best"]
        self.wait = d["wait"]
        self.stopped = d["stopped"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device, log_interval, writer, global_step):
    model.train()
    loss_m = AverageMeter()
    acc_m = AverageMeter()

    pbar = tqdm(loader, desc="Train", leave=False, unit="batch")
    for i, (imgs, labels) in enumerate(pbar):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        bs = imgs.size(0)
        loss_m.update(loss.item(), bs)
        acc_m.update(accuracy(out, labels), bs)

        if (i + 1) % log_interval == 0:
            writer.add_scalar("train/loss_step", loss_m.val, global_step)
            writer.add_scalar("train/acc_step", acc_m.val, global_step)

        pbar.set_postfix(loss=f"{loss_m.avg:.4f}", acc=f"{acc_m.avg:.4f}")
        global_step += 1

    return loss_m.avg, acc_m.avg, global_step


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_m = AverageMeter()
    acc_m = AverageMeter()

    for imgs, labels in tqdm(loader, desc="Val  ", leave=False, unit="batch"):
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss = criterion(out, labels)
        bs = imgs.size(0)
        loss_m.update(loss.item(), bs)
        acc_m.update(accuracy(out, labels), bs)

    return loss_m.avg, acc_m.avg


def build_scheduler(optimizer, cfg: dict, num_train_steps: int):
    name = cfg["train"].get("lr_scheduler", "cosine")
    if name == "cosine":
        warmup = cfg["train"].get("warmup_epochs", 1)
        total = cfg["train"]["epochs"] - warmup
        return CosineAnnealingLR(optimizer, T_max=total, eta_min=1e-6)
    elif name == "step":
        return StepLR(optimizer, step_size=cfg["train"]["step_size"], gamma=cfg["train"]["gamma"])
    else:
        raise ValueError(f"Unknown lr_scheduler: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--device", default=None, help="cuda | cpu (auto-detect if omitted)")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = merge_args(cfg, args)

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # Paths
    splits_dir = Path(cfg["data"]["splits_dir"])
    ckpt_dir = Path(cfg["checkpoint"]["dir"])
    log_dir = Path(cfg["logging"]["dir"])

    # Data
    num_workers = cfg["data"]["num_workers"]
    pin_memory = cfg["data"].get("pin_memory", True) and device.type == "cuda"
    batch_size = cfg["train"]["batch_size"]

    train_ds = CatDogDataset(splits_dir / "train.csv", transform=get_transforms("train"))
    val_ds = CatDogDataset(splits_dir / "val.csv", transform=get_transforms("val"))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)

    log.info(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # Model
    model = build_model(
        num_classes=cfg["model"]["num_classes"],
        pretrained=cfg["model"]["pretrained"],
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    # Exclude bias and BatchNorm parameters from weight decay (standard practice)
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg["train"]["weight_decay"]},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg["train"]["lr"],
    )
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))

    # Early stopping
    es_cfg = cfg.get("early_stopping", {})
    es_monitor = es_cfg.get("monitor", "val_acc")
    es_mode = "min" if es_monitor == "val_loss" else "max"
    stopper = EarlyStopping(
        patience=es_cfg.get("patience", 5),
        min_delta=es_cfg.get("min_delta", 1e-4),
        mode=es_mode,
    )

    # Resume
    start_epoch = 1
    best_val_acc = 0.0
    global_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        global_step = ckpt.get("global_step", 0)
        if "early_stop_state" in ckpt:
            stopper.load_state_dict(ckpt["early_stop_state"])
        log.info(f"Resumed from epoch {ckpt['epoch']}  best_val_acc={best_val_acc:.4f}")

    writer = SummaryWriter(log_dir=str(log_dir))
    log_interval = cfg["logging"].get("log_interval", 10)
    save_top_k = cfg["checkpoint"].get("save_top_k", 3)
    num_epochs = cfg["train"]["epochs"]

    log.info(
        f"Training for {num_epochs} epochs  lr={cfg['train']['lr']}  "
        f"weight_decay={cfg['train']['weight_decay']}  "
        f"early_stopping(patience={stopper.patience}, monitor={es_monitor})"
    )

    for epoch in range(start_epoch, num_epochs + 1):
        t0 = time.time()

        train_loss, train_acc, global_step = train_one_epoch(
            model, train_loader, criterion, optimizer, device, log_interval, writer, global_step
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        log.info(
            f"Epoch {epoch:3d}/{num_epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}  "
            f"({elapsed:.1f}s)"
        )

        writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("acc", {"train": train_acc, "val": val_acc}, epoch)
        writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)

        is_best = val_acc > best_val_acc
        best_val_acc = max(best_val_acc, val_acc)

        # Early stopping check — must run after best_val_acc update
        es_metric = val_acc if es_monitor == "val_acc" else val_loss
        should_stop = stopper.step(es_metric)
        patience_str = f"ES [{stopper.wait}/{stopper.patience}]"
        writer.add_scalar("early_stop/patience_counter", stopper.wait, epoch)

        save_checkpoint(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc": val_acc,
                "best_val_acc": best_val_acc,
                "global_step": global_step,
                "early_stop_state": stopper.state_dict(),
                "config": cfg,
            },
            ckpt_dir,
            is_best=is_best,
            epoch=epoch,
        )
        purge_old_checkpoints(ckpt_dir, keep=save_top_k)

        log.info(f"  {patience_str}")

        if should_stop:
            log.info(
                f"Early stopping triggered after epoch {epoch} "
                f"(no improvement in {stopper.patience} epochs). "
                f"Best {es_monitor}={stopper.best:.4f}"
            )
            break

    writer.close()

    # Always report using the best checkpoint
    log.info(f"Training complete. Best val_acc={best_val_acc:.4f}")
    log.info(f"Best checkpoint: {ckpt_dir / 'best.pth'}")


if __name__ == "__main__":
    main()
