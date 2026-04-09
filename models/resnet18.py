"""ResNet-18 model for binary cat/dog classification."""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


def build_model(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """
    Load torchvision ResNet-18 and replace the final FC layer.

    Args:
        num_classes: number of output classes (2 for cat/dog).
        pretrained:  initialise with ImageNet weights when True.

    Returns:
        nn.Module ready for fine-tuning or training from scratch.
    """
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def load_checkpoint(ckpt_path: str, device: torch.device, num_classes: int = 2) -> tuple[nn.Module, dict]:
    """
    Load a model from a checkpoint file.

    Returns:
        (model, meta) where meta contains epoch, best_val_acc, etc.
    """
    ckpt = torch.load(ckpt_path, map_location=device)
    model = build_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, meta
