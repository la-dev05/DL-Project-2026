"""Model factory.

  unet       U-Net (Ronneberger et al. 2015), trained from scratch
  ritnet     RITnet (Chaudhary et al. 2019), trained from scratch
  segformer  SegFormer mit-b3 (Xie et al. 2021), ImageNet-pretrained encoder: our baseline
  encunet    OURS: ConvNeXt-Tiny encoder (ImageNet-22k) + U-Net decoder (seg/models/baselines.py)
Every model takes ImageNet-normalised RGB and returns logits (B, C, H, W) at the input resolution.
"""
from __future__ import annotations

import torch.nn as nn

from seg.models.unet import UNet

NAMES = ["unet", "ritnet", "segformer", "encunet"]


def build_model(cfg: dict, load_checkpoint: bool = True):
    """Returns (model, info dict). load_checkpoint=False skips downloading pretrained weights
    (used when the weights come from a saved run instead)."""
    name = cfg["model"]["name"]
    n = len(cfg["data"]["classes"])
    if name == "unet":
        return UNet(n, **cfg["model"]["unet"]), {}
    if name in ("ritnet", "segformer", "encunet"):
        from seg.models.baselines import EncUNet, RITnet, SegFormer
        kw = dict(cfg["model"].get(name) or {})
        if name == "ritnet":
            return RITnet(n, **kw), {}
        if name == "segformer":
            return SegFormer(n, pretrained=load_checkpoint, **kw), {}
        return EncUNet(n, pretrained=load_checkpoint, **kw), {}
    raise KeyError(f"unknown model {name}; choose from {NAMES}")


def seg_logits(model, x):
    return model(x)


def n_params(model: nn.Module, prefix_filter=None) -> int:
    return sum(p.numel() for n, p in model.named_parameters() if prefix_filter is None or prefix_filter(n))
