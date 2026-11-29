"""Sample pictures for the final report: dataset examples, each training step on one real photo, and test
predictions (SegFormer baseline vs ours). Writes small JPEG tiles + manifest.json to --out.

The tiles contain MOBIUS / SBVPI / FFHQ images: research use only. Keep --out inside runs/ (git-ignored).
Usage (on the HPC, where the data is): python scripts/make_samples.py --out runs/_samples
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.config import load_config  # noqa: E402
from seg.data.dataset import color_jitter, fit_square, load_index, place, read_pair, signed_distance  # noqa: E402
from seg.camera_aug import CameraAug  # noqa: E402
from eval import load_run, predict  # noqa: E402

COL = {1: (235, 64, 52), 2: (52, 168, 83), 3: (26, 115, 232)}  # sclera red, iris green, pupil blue (RGB)
T = 320  # tile size in px


def overlay(img, mask, ign=255, unk=254, a=0.5):
    out = img.astype(np.float32).copy()
    for c, rgb in COL.items():
        m = mask == c
        out[m] = out[m] * (1 - a) + np.array(rgb) * a
    hatch = ((np.add.outer(np.arange(mask.shape[0]), np.arange(mask.shape[1])) // 6) % 2 == 0)
    for v, g in ((ign, 150), (unk, 230)):
        m = (mask == v) & hatch
        out[m] = out[m] * 0.4 + g * 0.6
    return out.clip(0, 255).astype(np.uint8)


def sdf_vis(sdf_c):
    """Signed distance of one class: blue inside, red outside, white at the edge."""
    d = np.clip(sdf_c / 0.15, -1, 1)
    out = np.ones(d.shape + (3,), np.float32)
    out[..., 0] = np.where(d < 0, 1 + d, 1)
    out[..., 1] = 1 - np.abs(d)
    out[..., 2] = np.where(d > 0, 1 - d, 1)
    return (out * 255).astype(np.uint8)


def valid_box(mask, ign):
    ys, xs = np.where(mask != ign)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


class Tiles:
    def __init__(self, out):
        self.out, self.man = Path(out), {}
        self.out.mkdir(parents=True, exist_ok=True)

    def add(self, group, name, rgb, caption, box=None):
        f = f"{group}_{name}.jpg"
        if box is not None:  # show only the real photo, not the mirrored padding around it
            y0, y1, x0, x1 = box
            rgb = rgb[y0:y1, x0:x1]
        h, w = rgb.shape[:2]
        size = (T, max(1, round(T * h / w))) if w >= h else (max(1, round(T * w / h)), T)
        cv2.imwrite(str(self.out / f), cv2.cvtColor(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA),
                                                    cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
        self.man.setdefault(group, []).append({"file": f, "caption": caption})

    def save(self):
        (self.out / "manifest.json").write_text(json.dumps(self.man, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mobius_v2.yaml")
    ap.add_argument("--out", default="runs/_samples")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    print("classes:", cfg["data"]["classes"])
    idx = load_index(cfg["paths"]["index"])
    S, ign, unk = int(cfg["data"]["img_size"]), int(cfg["data"]["ignore_index"]), cfg["data"].get("unknown_index", 254)
    pick = lambda kind, split, n, step=37: [it for it in idx["items"] if it["kind"] == kind and it["split"] == split][::step][:n]  # noqa: E731
    tl = Tiles(a.out)
    sim = CameraAug(cfg, list(cfg["data"]["classes"]), ign)

    # 1. dataset examples: photo + label overlay
    for it in pick("mobius", "train", 4, 431):
        im, m = fit_square(*read_pair(idx["root"], it), S, ign)
        tl.add("data_mobius", it["id"], overlay(im, m, ign, unk), box=valid_box(m, ign), caption="MOBIUS: phone photo + hand-drawn label")
    for it in pick("sbvpi", "train", 2, 29):
        im, m = fit_square(*read_pair(idx["root"], it), S, ign)
        tl.add("data_sbvpi", it["id"], overlay(im, m, ign, unk), box=valid_box(m, ign), caption="SBVPI: high-resolution eye + full label")
    for it in pick("sbvpi_partial", "train", 1, 211):
        im, m = fit_square(*read_pair(idx["root"], it), S, ign)
        tl.add("data_sbvpi", it["id"], overlay(im, m, ign, unk), "SBVPI: only the sclera is labelled (rest unknown)")
    rng = np.random.default_rng(3)
    for it in pick("face", "train", 2, 97):
        img, m = read_pair(idx["root"], it)
        h, w = m.shape
        side = 0.45 * min(h, w)
        c = (rng.uniform(side / 2, w - side / 2), rng.uniform(side / 2, h - side / 2))
        im, mk = place(img, m, S, ign, c, S / side, 0.0, (S / 2, S / 2))
        tl.add("data_face", it["id"], overlay(im, mk, ign, unk), "Face photo: skin, hair, glasses = background (eyes striped, not scored)")

    # 2. training steps on one MOBIUS training photo
    it = pick("mobius", "train", 1, 977)[0]
    img, m = read_pair(idx["root"], it)
    im0, m0 = fit_square(img, m, S, ign)
    b0 = valid_box(m0, ign)
    tl.add("steps", "1_photo", im0, "1. Original photo", b0)
    tl.add("steps", "2_label", overlay(im0, m0, ign, unk), "2. Its label (red sclera, green iris, blue pupil)", b0)
    cx, cy, r = it["circle"]
    im1, m1 = place(img, m, S, ign, (cx, cy), 0.30 * S / r, 12.0, (S / 2 + 20, S / 2 - 10))
    tl.add("steps", "3_crop", overlay(im1, m1, ign, unk), "3. Close-up crop around the iris, slightly rotated")
    im2, m2 = im1[:, ::-1].copy(), m1[:, ::-1].copy()
    im2 = color_jitter(im2, cfg["aug"]["color_jitter"], np.random.default_rng(5))
    tl.add("steps", "4_flip", im2, "4. Mirror + colour change")
    im3, _ = sim.degrade(im2, m2, "glare", 3, seed=11)
    tl.add("steps", "5_glare", im3, "5. Added glare")
    im4, _ = sim.degrade(im2, m2, "blur", 3, seed=12)
    tl.add("steps", "5_blur", im4, "5. Or added blur")
    im5, _ = sim.degrade(im2, m2, "dark", 3, seed=13)
    tl.add("steps", "5_dark", im5, "5. Or a dark photo")
    sdf = signed_distance(m2, len(cfg["data"]["classes"]), ign, unk)
    tl.add("steps", "6_sdf", sdf_vis(sdf[1]), "6. Distance to the iris edge (used by boundary loss)")

    # 3. test predictions: baseline vs ours
    dev = torch.device(a.device)
    models = {k: load_run(Path("runs") / k, dev) for k in ("b_segformer", "o_full")}
    pred1 = {k: predict(mod, c, [im3], dev)[0] for k, (mod, c) in models.items()}
    tl.add("steps", "7_pred", overlay(im3, pred1["o_full"], ign, unk), "7. Our trained model's answer on step 5")

    cases = []
    test = pick("mobius", "test", 3, 127)
    im, mk = fit_square(*read_pair(idx["root"], test[0]), S, ign)
    cases.append(("normal", "Normal photo", im, mk, valid_box(mk, ign)))
    tt = test[1]
    c = tt["circle"]
    im, mk = place(*read_pair(idx["root"], tt), S, ign, c[:2], 0.45 * S / c[2], 0.0, (S / 2, S / 2))
    cases.append(("close", "Very close-up (iris 45%)", im, mk, None))
    im, mk = fit_square(*read_pair(idx["root"], test[2]), S, ign)
    im, _ = sim.degrade(im, mk, "glare", 5, seed=21)
    cases.append(("glare", "Strong glare", im, mk, valid_box(mk, ign)))
    ft = pick("face", "face_test", 1, 13)[0]
    img, m = read_pair(idx["root"], ft)
    h, w = m.shape
    side = 0.38 * min(h, w)
    im, mk = place(img, m, S, ign, (w * 0.5, h * 0.78), S / side, 0.0, (S / 2, S / 2))
    cases.append(("face", "No eye (lower face)", im, mk, None))
    for key, title, im, mk, bx in cases:
        tl.add("pred_" + key, "0_photo", im, title, bx)
        tl.add("pred_" + key, "1_truth", overlay(im, mk, ign, unk), "True label", bx)
        for k, nm in (("b_segformer", "SegFormer (baseline)"), ("o_full", "Ours")):
            p = predict(*models[k], [im], dev)[0]
            tl.add("pred_" + key, "2_" + k, overlay(im, p, ign, unk), nm, bx)
    tl.save()
    print("wrote", a.out, sum(len(v) for v in tl.man.values()), "tiles")


if __name__ == "__main__":
    main()
