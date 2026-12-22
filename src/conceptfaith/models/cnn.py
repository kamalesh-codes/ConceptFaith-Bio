"""Image-level BB-CNN: ImageNet-pretrained ResNet-18 on 224x224 3-channel fields."""
from __future__ import annotations

import torch
import torch.nn as nn


def build_bbcnn(n_classes: int = 13, pretrained: bool = True, dropout: float = 0.0) -> nn.Module:
    """ResNet-18 with a fresh ``n_classes`` head.

    Pretrained weights are fetched from torchvision. If the download fails
    (offline node) a clear warning is printed and random initialisation is used;
    this is logged in the training metadata by the caller.
    """
    from torchvision.models import ResNet18_Weights, resnet18

    weights = None
    if pretrained:
        try:
            weights = ResNet18_Weights.IMAGENET1K_V1
            model = resnet18(weights=weights)
        except Exception as exc:  # pragma: no cover - offline environments
            print(f"[bbcnn] WARNING: could not load pretrained ResNet-18 weights ({exc}); using random init")
            model = resnet18(weights=None)
    else:
        model = resnet18(weights=None)

    if dropout and dropout > 0:
        model.fc = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(model.fc.in_features, n_classes))
    else:
        model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def aggregate_well_logits(logits: torch.Tensor, well_ids: torch.Tensor, n_wells: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean field logits per well.

    ``logits`` is ``(n_fields, n_classes)``, ``well_ids`` is ``(n_fields,)`` with
    values in ``[0, n_wells)``. Returns ``(well_logits (n_wells, C), counts (n_wells,))``.
    Wells with no fields receive zeros and count 0.
    """
    n_classes = logits.shape[1]
    sums = torch.zeros(n_wells, n_classes, dtype=logits.dtype, device=logits.device)
    counts = torch.zeros(n_wells, dtype=logits.dtype, device=logits.device)
    sums.index_add_(0, well_ids.long(), logits)
    counts.index_add_(0, well_ids.long(), torch.ones_like(well_ids, dtype=logits.dtype, device=logits.device))
    out = sums / counts.clamp_min(1.0).unsqueeze(1)
    return out, counts


def freeze_bn_except(model: nn.Module) -> None:
    """Optional helper: keep BatchNorm running stats fixed (not used by default)."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
