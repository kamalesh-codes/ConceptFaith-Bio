"""Minimal Grad-CAM for the image-level BB-CNN (last convolutional block).

Grad-CAM is used for qualitative figures only (protocol section 3); it is not a
concept explanation and supports no concept-level faithfulness claim.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def default_target_layer(model: torch.nn.Module):
    # ResNet-18: last residual block's second conv (7x7 feature map for 224 input)
    if hasattr(model, "layer4"):
        return model.layer4[-1].conv2
    raise ValueError("model has no layer4; pass target_layer explicitly")


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module | None = None):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer if target_layer is not None else default_target_layer(model)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd = self.target_layer.register_forward_hook(self._forward_hook)
        self._bwd = self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove(self) -> None:
        self._fwd.remove()
        self._bwd.remove()

    def __call__(self, x: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cams (B,H,W) in [0,1], logits (B,C))`` for per-sample targets."""
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)
            scores = logits.gather(1, targets.long().view(-1, 1)).sum()
            scores.backward()
        with torch.no_grad():
            act = self.activations
            grad = self.gradients
            if act is None or grad is None:
                raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[:, 0]
            cam = cam - cam.amin(dim=(1, 2), keepdim=True)
            denom = cam.amax(dim=(1, 2), keepdim=True)
            cam = torch.where(denom > 1e-12, cam / denom.clamp_min(1e-12), torch.zeros_like(cam))
            logits_out = logits.detach().float()
        self.model.zero_grad(set_to_none=True)
        if was_training:
            self.model.train()
        return cam.detach().float().cpu(), logits_out.cpu()


def gradcam_for_batch(model: torch.nn.Module, x: torch.Tensor, targets: torch.Tensor,
                      target_layer: torch.nn.Module | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    gc = GradCAM(model, target_layer=target_layer)
    try:
        return gc(x, targets)
    finally:
        gc.remove()
