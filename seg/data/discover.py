"""Find image/mask pairs in an unknown folder layout and decode masks to class indices.

The exact MOBIUS mask layout is not known in advance, so nothing here hard-codes folder names:

  1. Every image file under the root is either a PHOTO or a MASK. A file is a mask when its path
     (folders + name, lower case) contains one of `mask_keywords`, or it is a PNG/BMP next to JPG photos.
  2. Each file gets a matching key: its stem in lower case with class words / "mask" removed.
     `1_1i_Ll_1.jpg`, `masks/1_1i_Ll_1.png` and `sclera/1_1i_Ll_1_sclera.png` all get key `1_1i_ll_1`.
  3. Keys with a photo and at least one mask become pairs. Several masks with class keywords ->
     binary per-class masks; one mask -> colour-coded (3 channels) or index (1 channel) mask.
"""
from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MOBIUS = re.compile(r"(\d+)_(\d)([inp])_([LR])([lrsu])_(\w+?)$")
SBVPI = re.compile(r"(\d+)([LR])_([lrsu])_(\d+)$")


def _norm_key(stem: str, drop_words: list[str]) -> str:
    s = stem.lower()
    for w in sorted(drop_words, key=len, reverse=True):
        s = re.sub(rf"(^|[_\-. ]){re.escape(w)}(?=$|[_\-. ])", r"\1", s)
    return re.sub(r"[_\-. ]+", "_", s).strip("_")


def is_mask_path(rel: str, mcfg: dict) -> bool:
    parts = [p.lower() for p in Path(rel).parts]
    words = set()
    for p in parts:
        words.update(w for w in re.split(r"[_\-. /]+", Path(p).stem if p == parts[-1] else p) if w)
    return any(k in words for k in mcfg["mask_keywords"])


def class_of_path(rel: str, mcfg: dict) -> str | None:
    """For binary masks: which class does this path belong to (by keyword)."""
    low = rel.lower()
    hit = None
    for cls, kws in mcfg.get("binary_keywords", {}).items():
        for k in kws:
            if re.search(rf"(^|[^a-z]){re.escape(k)}($|[^a-z])", low):
                hit = cls  # last match wins (deepest keyword)
    return hit


def person_of(stem: str) -> str:
    m = MOBIUS.search(stem)
    if m:
        return f"mobius/{int(m[1])}"
    m = SBVPI.search(stem)
    if m:
        return f"sbvpi/{int(m[1])}"
    m = re.search(r"\d+", stem)
    return f"other/{int(m[0])}" if m else f"other/{stem}"


def meta_of(stem: str) -> dict:
    m = MOBIUS.search(stem)
    if not m:
        return {}
    return {"phone": m[2], "light": m[3], "eye": m[4], "gaze": m[5], "n": m[6]}


def discover(files: list[str], mcfg: dict) -> tuple[list[dict], dict]:
    """files: paths relative to the root. Returns (pairs, stats)."""
    drop = list(mcfg["mask_keywords"]) + [k for v in mcfg.get("binary_keywords", {}).values() for k in v]
    photos, masks = {}, defaultdict(list)
    n_img = 0
    jpg_keys = {_norm_key(Path(r).stem, drop) for r in files if Path(r).suffix.lower() in (".jpg", ".jpeg")}
    for rel in files:
        ext = Path(rel).suffix.lower()
        if ext not in IMG_EXT or "__macosx" in rel.lower():
            continue
        n_img += 1
        key = _norm_key(Path(rel).stem, drop)
        lossless_twin = ext in (".png", ".bmp", ".tif", ".tiff") and key in jpg_keys
        if is_mask_path(rel, mcfg) or lossless_twin:
            masks[key].append(rel)
        else:
            if key in photos and ext not in (".jpg", ".jpeg"):
                continue  # keep the JPEG photo if both exist
            photos[key] = rel
    pairs, mode_count = [], defaultdict(int)
    for key, ims in masks.items():
        if key not in photos:
            continue
        if mcfg["mode"] in ("binary",) or (mcfg["mode"] == "auto" and len(ims) > 1):
            per = {}
            for rel in ims:
                c = class_of_path(rel, mcfg)
                if c:
                    per[c] = rel
            if not per:
                continue
            mode = "binary"
            entry = {"masks": per}
        else:
            mode = mcfg["mode"] if mcfg["mode"] != "auto" else "single"
            entry = {"mask": sorted(ims)[0]}
        mode_count[mode] += 1
        stem = Path(photos[key]).stem
        pairs.append({"key": key, "image": photos[key], "mode": mode, "person": person_of(stem),
                      "meta": meta_of(stem), **entry})
    stats = {"image_files": n_img, "photos": len(photos), "mask_keys": len(masks), "pairs": len(pairs),
             "modes": dict(mode_count), "photos_without_mask": len(set(photos) - set(masks)),
             "masks_without_photo": len(set(masks) - set(photos))}
    return sorted(pairs, key=lambda p: p["key"]), stats


# ----------------------------------------------------------------------------- mask decoding
def decode_colour(rgb: np.ndarray, mcfg: dict, classes: list[str]) -> np.ndarray:
    pal, lab = [], []
    for name, cols in mcfg["colours"].items():
        if name not in classes:
            continue
        for c in cols:
            pal.append(c)
            lab.append(classes.index(name))
    pal = np.array(pal, np.float32)
    d = ((rgb[:, :, None, :].astype(np.float32) - pal[None, None]) ** 2).sum(-1)
    j = d.argmin(-1)
    out = np.array(lab, np.uint8)[j]
    out[np.sqrt(d.min(-1)) > mcfg["colour_tol"]] = 0
    return out


def decode_index(gray: np.ndarray, mcfg: dict, classes: list[str]) -> np.ndarray:
    out = np.zeros(gray.shape, np.uint8)
    for v, name in mcfg["index_values"].items():
        if name in classes:
            out[gray == int(v)] = classes.index(name)
    return out


def decode_binary(per_class: dict, mcfg: dict, classes: list[str]) -> np.ndarray:
    """per_class: {class name: mask array}. Painted in class order (later on top)."""
    shape = next(iter(per_class.values())).shape[:2]
    out = np.zeros(shape, np.uint8)
    for ci, name in enumerate(classes):
        if name in per_class:
            m = per_class[name]
            if m.ndim == 3:
                m = m.max(2)
            out[m > mcfg["binary_threshold"]] = ci
    return out


def read_any(path_or_bytes, flags=cv2.IMREAD_UNCHANGED) -> np.ndarray:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        a = cv2.imdecode(np.frombuffer(path_or_bytes, np.uint8), flags)
    else:
        a = cv2.imread(str(path_or_bytes), flags)
    if a is None:
        raise IOError(f"cannot read {path_or_bytes if not isinstance(path_or_bytes, (bytes, bytearray)) else 'bytes'}")
    if a.ndim == 3 and a.shape[2] == 4:
        a = a[..., :3]
    if a.ndim == 3:
        a = a[..., ::-1].copy()  # BGR -> RGB
    return a


def decode_mask(arr_or_dict, mode: str, mcfg: dict, classes: list[str]) -> np.ndarray:
    if mode == "binary":
        return decode_binary(arr_or_dict, mcfg, classes)
    a = arr_or_dict
    if mode == "index" or (a.ndim == 2 and mode in ("single", "auto")):
        if a.ndim == 3:
            a = a[..., 0]
        return decode_index(a, mcfg, classes)
    if a.ndim == 3 and np.ptp(a.astype(np.int16), axis=2).max() == 0 and mode != "colour":
        return decode_index(a[..., 0], mcfg, classes)  # grey stored as RGB
    return decode_colour(a, mcfg, classes)


def split_by_person(persons: list[str], fracs, seed: int) -> dict:
    uniq = sorted(set(persons))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_tr = int(math.floor(fracs[0] * n + 0.5))
    n_va = int(math.floor(fracs[1] * n + 0.5))
    out = {}
    for i, p in enumerate(uniq):
        out[p] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    return out


def walk(root: str) -> list[str]:
    out = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            out.append(os.path.relpath(os.path.join(dp, f), root))
    return sorted(out)
