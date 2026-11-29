"""Dataset over a split file (index.json) written by scripts/prepare.py or scripts/make_toy_data.py.

index.json = {"classes": [...], "items": [{"id", "image", "mask", "person", "split", ...}]}
Image / mask paths are relative to the folder of index.json. Masks are single-channel PNGs holding
class indices (already decoded from the dataset's own format by prepare.py).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_index(path: str) -> dict:
    with open(path) as f:
        idx = json.load(f)
    idx["root"] = str(Path(path).resolve().parent)
    return idx


def read_pair(root: str, item: dict) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(str(Path(root) / item["image"]), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(item["image"])
    mask = cv2.imread(str(Path(root) / item["mask"]), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise IOError(item["mask"])
    if mask.ndim == 3:
        mask = mask[..., 0]
    return img[..., ::-1].copy(), mask


def fit_square(img, mask, size, ignore, scale=1.0, angle=0.0, shift=(0.0, 0.0)):
    """Scale so the LONGER side is size*scale, rotate about the centre, place in a size x size frame.
    Image borders are reflected (looks natural to the network); mask borders are `ignore`."""
    h, w = mask.shape[:2]
    s = size * scale / max(h, w)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, s)
    M[0, 2] += size / 2 - w / 2 + shift[0]
    M[1, 2] += size / 2 - h / 2 + shift[1]
    im = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    mk = cv2.warpAffine(mask, M, (size, size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=int(ignore))
    return im, mk


def place(img, mask, size, ignore, centre_xy, scale, angle, out_xy):
    """Affine crop: the source point centre_xy lands at out_xy in a size x size frame, scaled by `scale`
    and rotated by `angle`. Image borders reflected, mask borders `ignore` (as fit_square)."""
    M = cv2.getRotationMatrix2D((float(centre_xy[0]), float(centre_xy[1])), angle, scale)
    M[0, 2] += out_xy[0] - centre_xy[0]
    M[1, 2] += out_xy[1] - centre_xy[1]
    interp = cv2.INTER_AREA if scale < 0.5 else cv2.INTER_LINEAR
    im = cv2.warpAffine(img, M, (size, size), flags=interp, borderMode=cv2.BORDER_REFLECT_101)
    mk = cv2.warpAffine(mask, M, (size, size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=int(ignore))
    return im, mk


def color_jitter(img: np.ndarray, cj: dict, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float32) / 255.0
    b = 1 + rng.uniform(-cj["brightness"], cj["brightness"])
    c = 1 + rng.uniform(-cj["contrast"], cj["contrast"])
    x = (x - x.mean()) * c + x.mean()
    x = x * b
    hsv = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2HSV)
    hsv[..., 1] *= 1 + rng.uniform(-cj["saturation"], cj["saturation"])
    hsv[..., 0] = (hsv[..., 0] + 360 * rng.uniform(-cj["hue"], cj["hue"])) % 360
    x = cv2.cvtColor(np.clip(hsv, [0, 0, 0], [360, 1, 1]).astype(np.float32), cv2.COLOR_HSV2RGB)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def signed_distance(mask: np.ndarray, n_classes: int, ignore: int, unknown: int | None = None) -> np.ndarray:
    """(C-1, H, W) signed distance to each foreground class boundary, negative inside, in units of
    the image size (Kervadec et al. 2019). Absent class -> +1 everywhere; ignore pixels -> 0."""
    S = max(mask.shape)
    out = np.ones((n_classes - 1,) + mask.shape, np.float32)
    for c in range(1, n_classes):
        pos = mask == c
        if pos.any():
            neg = ~pos
            out[c - 1] = (distance_transform_edt(neg) * neg - (distance_transform_edt(pos) - 1) * pos) / S
    out[:, mask == ignore] = 0
    if unknown is not None:
        out[:, mask == unknown] = 0
    return out


def lower_res(img: np.ndarray, factor: float) -> np.ndarray:
    """Low-resolution version of a frame at the SAME pixel size: shrink by `factor` (area averaging, like a
    smaller sensor / a far-away eye), then stretch back with bilinear interpolation. The detail is gone, the
    size (and so the mask) stays the same."""
    if not factor or factor <= 1:
        return img
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w / factor)), max(1, round(h / factor))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def to_tensor(img_u8: np.ndarray, normalise: bool = True) -> torch.Tensor:
    """uint8 RGB (H, W, 3) -> float tensor (3, H, W), ImageNet-normalised (all models take this input)."""
    x = img_u8.astype(np.float32) / 255.0
    if normalise:
        x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class SegDataset(Dataset):
    def __init__(self, cfg: dict, split: str, train: bool, sim: bool | None = None, limit: int | None = None,
                 with_sdf: bool | None = None):
        self.cfg = cfg
        idx = load_index(cfg["paths"]["index"])
        self.root = idx["root"]
        self.classes = list(cfg["data"]["classes"])
        if idx.get("classes") and list(idx["classes"]) != self.classes:
            raise ValueError(f"index classes {idx['classes']} != config classes {self.classes}: re-run prepare")
        self.items = [it for it in idx["items"] if it["split"] == split][:limit]
        self.train = train
        self.size = int(cfg["data"]["img_size"])
        self.ignore = int(cfg["data"]["ignore_index"])
        self.unknown = cfg["data"].get("unknown_index")  # partial labels: "not sclera, class unknown"
        self.aug = cfg["aug"]
        use_sim = cfg["aug"]["sim"]["enabled"] if sim is None else sim
        self.sim = None
        if train and use_sim:  # camera effects (seg/camera_aug.py)
            from seg.camera_aug import CameraAug
            self.sim = CameraAug(cfg, self.classes, self.ignore)
        self.with_sdf = (cfg["loss"]["boundary"] > 0) if with_sdf is None else with_sdf
        self.epoch = 0
        self.normalise = True

    def __len__(self):
        return len(self.items)

    def raw(self, i):
        """Letterboxed uint8 image + mask at eval size (no augmentation)."""
        img, mask = read_pair(self.root, self.items[i])
        return fit_square(img, mask, self.size, self.ignore)

    def __getitem__(self, i):
        it = self.items[i]
        img, mask = read_pair(self.root, it)
        if self.train:
            rng = np.random.default_rng((self.cfg["train"]["seed"] * 1_000_003 + self.epoch * 7919 + i) % (1 << 63)
                                        if self.cfg["train"].get("deterministic") else None)
            a = self.aug
            ang = rng.uniform(-a["rotate"], a["rotate"])
            z, fc = a.get("zoom"), a.get("face_crop")
            kind, circ = it.get("kind"), it.get("circle")
            S = self.size
            if kind == "face" and fc:  # a random window of a face photo (hair, skin, nostrils, eyes ignored)
                h, w = mask.shape[:2]
                side = rng.uniform(*fc["side"]) * min(h, w)
                c = (rng.uniform(side / 2, w - side / 2), rng.uniform(side / 2, h - side / 2))
                img, mask = place(img, mask, S, self.ignore, c, S / side, ang, (S / 2, S / 2))
            elif z and circ and rng.random() < z["p"]:  # iris-centred zoom: iris radius = r_frac of the frame
                lo, hi = z["r_frac"]
                rf = math.exp(rng.uniform(math.log(lo), math.log(hi)))
                j = z["jitter"] * S
                img, mask = place(img, mask, S, self.ignore, circ[:2], rf * S / circ[2], ang,
                                  (S / 2 + rng.uniform(-j, j), S / 2 + rng.uniform(-j, j)))
            else:
                sc = rng.uniform(*a["scale"])
                slack = abs(sc - 1) * S / 2 + 0.05 * S
                img, mask = fit_square(img, mask, S, self.ignore, sc, ang,
                                       (rng.uniform(-slack, slack), rng.uniform(-slack, slack)))
            if rng.random() < a["hflip"]:
                img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
            img = color_jitter(img, a["color_jitter"], rng)
            if self.sim is not None and rng.random() < a["sim"]["p"]:
                img, mask = self.sim.random(img, mask, rng)
        else:
            img, mask = fit_square(img, mask, self.size, self.ignore)
        img = lower_res(img, float(self.cfg["data"].get("lowres_factor", 1)))  # resolution study (train + val)
        out = {"image": to_tensor(img, self.normalise), "mask": torch.from_numpy(mask.astype(np.int64)), "idx": i}
        if self.with_sdf:
            out["sdf"] = torch.from_numpy(signed_distance(mask, len(self.classes), self.ignore, self.unknown))
        return out
