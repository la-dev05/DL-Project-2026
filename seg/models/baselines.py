"""Published baselines and our final segmentation model (all trained from the same pipeline).

  ritnet    RITnet (Chaudhary et al., ICCVW 2019): DenseNet-style encoder-decoder, winner of the
            OpenEDS 2019 eye-segmentation challenge. Re-implemented from the authors' public code
            (bitbucket.org/eye-ush/ritnet, DenseNet2D), RGB input instead of grey.
            RITnet is MIT licensed; its notice is in LICENSE.
  segformer SegFormer (Xie et al., NeurIPS 2021) from Hugging Face transformers, ImageNet-pretrained
            MiT encoder + all-MLP decoder. Our main baseline.
  encunet   OURS: ImageNet-pretrained CNN encoder (timm) + U-Net-style decoder with skip connections
            and a full-resolution image stem, trained end to end.
Every model returns logits at the input resolution, (B, n_classes, H, W).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ RITnet (DenseNet2D)
class _Down(nn.Module):
    def __init__(self, i, o, down, drop=0.0):
        super().__init__()
        self.pool = nn.AvgPool2d(2) if down else nn.Identity()
        self.conv1 = nn.Conv2d(i, o, 3, padding=1)
        self.conv21 = nn.Conv2d(i + o, o, 1)
        self.conv22 = nn.Conv2d(o, o, 3, padding=1)
        self.conv31 = nn.Conv2d(i + 2 * o, o, 1)
        self.conv32 = nn.Conv2d(o, o, 3, padding=1)
        self.act = nn.LeakyReLU()
        self.bn = nn.BatchNorm2d(o)
        self.drop = nn.Dropout(drop) if drop else nn.Identity()

    def forward(self, x):
        x = self.pool(x)
        x1 = self.act(self.drop(self.conv1(x)))
        x21 = torch.cat([x, x1], 1)
        x22 = self.act(self.drop(self.conv22(self.conv21(x21))))
        x31 = torch.cat([x21, x22], 1)
        return self.bn(self.act(self.drop(self.conv32(self.conv31(x31)))))


class _Up(nn.Module):
    def __init__(self, skip, i, o, drop=0.0):
        super().__init__()
        self.conv11 = nn.Conv2d(skip + i, o, 1)
        self.conv12 = nn.Conv2d(o, o, 3, padding=1)
        self.conv21 = nn.Conv2d(skip + i + o, o, 1)
        self.conv22 = nn.Conv2d(o, o, 3, padding=1)
        self.act = nn.LeakyReLU()
        self.drop = nn.Dropout(drop) if drop else nn.Identity()

    def forward(self, prev, x):
        x = F.interpolate(x, size=prev.shape[-2:], mode="nearest")
        x = torch.cat([x, prev], 1)
        x1 = self.act(self.drop(self.conv12(self.conv11(x))))
        x21 = torch.cat([x, x1], 1)
        return self.act(self.drop(self.conv22(self.conv21(x21))))


class RITnet(nn.Module):
    def __init__(self, n_classes: int, ch: int = 32, in_ch: int = 3, drop: float = 0.0):
        super().__init__()
        self.d1 = _Down(in_ch, ch, False, drop)
        self.d2, self.d3, self.d4, self.d5 = (_Down(ch, ch, True, drop) for _ in range(4))
        self.u1, self.u2, self.u3, self.u4 = (_Up(ch, ch, ch, drop) for _ in range(4))
        self.out = nn.Conv2d(ch, n_classes, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        x4 = self.d4(x3)
        x5 = self.d5(x4)
        y = self.u1(x4, x5)
        y = self.u2(x3, y)
        y = self.u3(x2, y)
        y = self.u4(x1, y)
        return self.out(y)

    encoder_prefixes: tuple = ()  # trained from scratch: one learning rate


# ------------------------------------------------------------------ SegFormer
class SegFormer(nn.Module):
    def __init__(self, n_classes: int, variant: str = "nvidia/mit-b3", pretrained: bool = True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(variant, num_labels=n_classes,
                                                                        ignore_mismatched_sizes=True)
        else:  # rebuilt from the saved run (weights come from best.pt)
            self.net = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(variant, num_labels=n_classes))

    def forward(self, x):
        logits = self.net(pixel_values=x).logits  # (B, C, H/4, W/4)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    encoder_prefixes = ("net.segformer.",)  # the pretrained MiT encoder


# ------------------------------------------------------------------ ours: pretrained encoder + U-Net decoder
def conv_bn(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class EncUNet(nn.Module):
    """timm encoder (4 stages, strides 4-32) -> decoder: at each scale upsample x2, concatenate the encoder
    feature of that scale (skip connection), two 3x3 conv-BN-ReLU. Last step joins a 2-conv stem on the
    full-resolution image so edges stay sharp. 1x1 conv -> class scores per pixel."""

    def __init__(self, n_classes: int, encoder: str = "convnext_tiny.fb_in22k_ft_in1k", pretrained: bool = True,
                 widths=(256, 160, 96, 64, 32)):
        super().__init__()
        import timm
        self.encoder = timm.create_model(encoder, pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        c4, c8, c16, c32 = self.encoder.feature_info.channels()
        w32, w16, w8, w4, w1 = widths
        self.c32 = conv_bn(c32, w32, 1)
        self.d16 = nn.Sequential(conv_bn(w32 + c16, w16), conv_bn(w16, w16))
        self.d8 = nn.Sequential(conv_bn(w16 + c8, w8), conv_bn(w8, w8))
        self.d4 = nn.Sequential(conv_bn(w8 + c4, w4), conv_bn(w4, w4))
        self.stem = nn.Sequential(conv_bn(3, 16), conv_bn(16, 16))
        self.d1 = nn.Sequential(conv_bn(w4 + 16, w1), conv_bn(w1, w1))
        self.cls = nn.Conv2d(w1, n_classes, 1)

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        f4, f8, f16, f32 = self.encoder(x)
        y = self.c32(f32)
        y = self.d16(torch.cat([self._up(y, f16), f16], 1))
        y = self.d8(torch.cat([self._up(y, f8), f8], 1))
        y = self.d4(torch.cat([self._up(y, f4), f4], 1))
        y = self.d1(torch.cat([self._up(y, x), self.stem(x)], 1))
        return self.cls(y)

    encoder_prefixes = ("encoder.",)
