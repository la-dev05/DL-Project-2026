"""Segmentation loss = w_ce * cross-entropy + w_dice * soft Dice + w_b(epoch) * boundary term.
Every term can be switched off (weight 0) for the ablation."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def soft_dice(logits, target, ignore, include_bg=False, eps=1.0):
    C = logits.shape[1]
    valid = (target != ignore).unsqueeze(1).float()
    p = logits.float().softmax(1) * valid
    t = F.one_hot(target.clamp(0, C - 1), C).permute(0, 3, 1, 2).float() * valid
    dims = (0, 2, 3)  # batch-level Dice per class (stable when a class is missing in one image)
    inter = (p * t).sum(dims)
    den = p.sum(dims) + t.sum(dims)
    dice = (2 * inter + eps) / (den + eps)
    if not include_bg:
        dice = dice[1:]
    return 1 - dice.mean()


def kervadec_boundary(logits, sdf):
    """Boundary loss (Kervadec et al., MIDL 2019): mean over pixels of softmax prob * signed distance
    to the ground-truth boundary (negative inside). Minimised when predicted regions match the GT."""
    p = logits.float().softmax(1)[:, 1:]
    return (p * sdf).mean()


def boundary_weighted_ce(logits, target, sdf, ignore, w0=5.0, sigma_px=3.0):
    """Simpler alternative: CE with extra weight on pixels near any GT class boundary."""
    S = max(target.shape[-2:])
    d = sdf.abs().amin(1) * S  # px to the nearest foreground-class boundary
    w = 1 + w0 * torch.exp(-(d ** 2) / (2 * sigma_px ** 2))
    ce = F.cross_entropy(logits.float(), target, ignore_index=ignore, reduction="none")
    valid = (target != ignore).float()
    return (ce * w * valid).sum() / (w * valid).sum().clamp(min=1)


class SegLoss:
    def __init__(self, cfg):
        self.l = cfg["loss"]
        self.ignore = int(cfg["data"]["ignore_index"])
        self.unknown = cfg["data"].get("unknown_index")

    def boundary_weight(self, epoch: int) -> float:
        ramp = max(1, int(self.l.get("boundary_rampup_epochs", 0)))
        return self.l["boundary"] * min(1.0, (epoch + 1) / ramp)

    def __call__(self, logits, batch, epoch=0):
        t = batch["mask"]
        parts = {}
        total = logits.new_zeros((), dtype=torch.float32)
        if self.unknown is not None:  # partial labels (SBVPI sclera-only): pixel is NOT sclera
            unk = t == int(self.unknown)
            if unk.any():
                p_s = logits.float().softmax(1)[:, 1][unk]
                parts["partial"] = -torch.log1p(-p_s.clamp(max=1 - 1e-4)).mean()
                total = total + float(self.l.get("partial", 1.0)) * parts["partial"]
            t = torch.where(unk, torch.full_like(t, self.ignore), t)
        if self.l["ce"] > 0:
            parts["ce"] = F.cross_entropy(logits.float(), t, ignore_index=self.ignore)
            total = total + self.l["ce"] * parts["ce"]
        if self.l["dice"] > 0:
            parts["dice"] = soft_dice(logits, t, self.ignore, self.l.get("dice_include_bg", False))
            total = total + self.l["dice"] * parts["dice"]
        wb = self.boundary_weight(epoch)
        if self.l["boundary"] > 0 and "sdf" in batch:
            if self.l["boundary_type"] == "kervadec":
                parts["boundary"] = kervadec_boundary(logits, batch["sdf"])
            else:
                parts["boundary"] = boundary_weighted_ce(logits, t, batch["sdf"], self.ignore)
            total = total + wb * parts["boundary"]
        return total, {k: float(v.detach()) for k, v in parts.items()}
