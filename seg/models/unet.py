"""U-Net baseline (Ronneberger et al. 2015): plain CNN encoder-decoder with skip connections.
BatchNorm + ReLU double convs, max-pool down, bilinear up + conv (no checkerboard artefacts)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def double_conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.reduce = nn.Conv2d(i, i // 2, 1)
        self.conv = double_conv(i // 2 + skip, o)

    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([self.reduce(x), s], 1))


class UNet(nn.Module):
    def __init__(self, n_classes: int, base: int = 32, depth: int = 4):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]  # e.g. 32, 64, 128, 256, 512
        self.inc = double_conv(3, ch[0])
        self.downs = nn.ModuleList([double_conv(ch[i], ch[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([Up(ch[i + 1], ch[i], ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], n_classes, 1)

    def forward(self, x):
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(F.max_pool2d(skips[-1], 2)))
        y = skips.pop()
        for up in self.ups:
            y = up(y, skips.pop())
        return self.head(y)
