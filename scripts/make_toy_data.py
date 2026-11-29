"""Tiny synthetic eye dataset for smoke tests (NOT for results).

Draws fake one-eye close-ups: skin background, almond-shaped eye opening (sclera), iris disc with
radial texture, pupil disc, random gaze offset, upper/lower lids hiding part of the iris, lashes,
a catch-light. Writes image JPGs, class-index mask PNGs and an index.json split by fake person id
(70/15/15, same format as scripts/prepare.py).

  python scripts/make_toy_data.py --out data/toy --n 200 --size 256
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.data.discover import split_by_person  # noqa: E402


def fake_eye(rng: np.random.Generator, S: int):
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    # skin with low-frequency shading and pores
    tone = np.array([rng.uniform(150, 235), rng.uniform(105, 185), rng.uniform(80, 160)], np.float32)
    shade = cv2.resize(rng.random((4, 4)).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC)
    img = tone[None, None] * (0.75 + 0.35 * shade[..., None])
    img += rng.normal(0, 4, (S, S, 1)).astype(np.float32)
    # eye opening: between an upper and a lower arc, almond shaped
    cx, cy = S / 2 + rng.normal(0, S * 0.04), S / 2 + rng.normal(0, S * 0.04)
    half_w = S * rng.uniform(0.36, 0.46)
    up_h, lo_h = S * rng.uniform(0.12, 0.22), S * rng.uniform(0.08, 0.16)
    t = np.clip((xx - cx) / half_w, -1, 1)
    inside_x = np.abs(xx - cx) < half_w
    upper = cy - up_h * (1 - t ** 2) ** 0.8
    lower = cy + lo_h * (1 - t ** 2) ** 0.9
    opening = inside_x & (yy > upper) & (yy < lower)
    # rotate the whole eye a little
    ang = rng.normal(0, 8)
    # iris / pupil with gaze offset
    r_iris = S * rng.uniform(0.11, 0.16)
    gx, gy = rng.uniform(-0.45, 0.45) * half_w, rng.uniform(-0.35, 0.3) * up_h
    ix, iy = cx + gx, cy + gy
    r_pup = r_iris * rng.uniform(0.25, 0.5)
    d = np.hypot(xx - ix, yy - iy)
    iris = (d < r_iris) & opening
    pupil = (d < r_pup) & opening
    # paint sclera (whitish, slightly pink towards the corners, a few veins)
    scl = np.array([rng.uniform(205, 245), rng.uniform(195, 235), rng.uniform(190, 230)], np.float32)
    corner = np.clip(np.abs(t), 0, 1)[..., None]
    sclera_col = scl * (1 - 0.15 * corner) + np.array([40, -10, -10], np.float32) * corner
    img = np.where(opening[..., None], sclera_col, img)
    veins = np.zeros((S, S), np.float32)
    for _ in range(rng.integers(2, 7)):
        p0 = (int(cx + rng.choice([-1, 1]) * half_w * rng.uniform(0.6, 1.0)), int(cy + rng.normal(0, lo_h * 0.3)))
        p1 = (int(ix + rng.normal(0, r_iris)), int(iy + rng.normal(0, r_iris * 0.5)))
        cv2.line(veins, p0, p1, 1.0, 1, cv2.LINE_AA)
    img = np.where(opening[..., None], img - veins[..., None] * np.array([0, 60, 60], np.float32), img)
    # iris: base colour + radial streaks + darker limbal ring
    base = np.array(rng.choice([[90, 60, 35], [60, 90, 120], [80, 110, 70], [50, 35, 25], [120, 100, 70]]), np.float32)
    base *= rng.uniform(0.8, 1.2)
    th = np.arctan2(yy - iy, xx - ix)
    streak = np.sin(th * rng.integers(20, 60) + rng.uniform(0, 6)) * 0.15 + rng.normal(0, 0.06, (S, S))
    ring = np.clip((d / r_iris - 0.8) / 0.2, 0, 1)
    iris_col = base[None, None] * (1 + streak[..., None]) * (1 - 0.45 * ring[..., None])
    img = np.where(iris[..., None], iris_col, img)
    img = np.where(pupil[..., None], np.array([12, 10, 10], np.float32) + rng.normal(0, 2, (S, S, 1)), img)
    # catch-light (label stays iris / pupil underneath)
    a = rng.uniform(0, 2 * math.pi)
    cv2.circle(img, (int(ix + 0.45 * r_iris * math.cos(a)), int(iy + 0.45 * r_iris * math.sin(a))),
               max(2, int(r_iris * rng.uniform(0.08, 0.18))), (250, 250, 250), -1, cv2.LINE_AA)
    # lid shadow + lashes along the upper lid
    lid_shadow = np.exp(-np.clip(yy - upper, 0, None) / (0.05 * S)) * opening
    img = img * (1 - 0.35 * lid_shadow[..., None])
    for _ in range(rng.integers(25, 60)):
        x0 = cx + rng.uniform(-0.95, 0.95) * half_w
        tt = (x0 - cx) / half_w
        y0 = cy - up_h * (1 - tt ** 2) ** 0.8
        L = S * rng.uniform(0.04, 0.09)
        aa = -math.pi / 2 + rng.normal(0, 0.3) + 0.6 * tt
        cv2.line(img, (int(x0), int(y0)), (int(x0 + L * math.cos(aa)), int(y0 + L * math.sin(aa))),
                 (25, 20, 18), 1, cv2.LINE_AA)
    mask = np.zeros((S, S), np.uint8)
    mask[opening] = 1
    mask[iris] = 2
    mask[pupil] = 3
    M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, 1.0)
    img = cv2.warpAffine(np.clip(img, 0, 255).astype(np.uint8), M, (S, S), borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(mask, M, (S, S), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    return img, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/toy")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--per_person", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    if not out.is_absolute():
        out = Path(__file__).resolve().parents[1] / out
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    items = []
    for i in range(a.n):
        img, mask = fake_eye(rng, a.size)
        pid = f"toy/{i // a.per_person}"
        stem = f"{i // a.per_person}_toy_{i:04d}"
        cv2.imwrite(str(out / "images" / f"{stem}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out / "masks" / f"{stem}.png"), mask)
        items.append({"id": stem, "image": f"images/{stem}.jpg", "mask": f"masks/{stem}.png", "person": pid})
    split = split_by_person([it["person"] for it in items], [0.7, 0.15, 0.15], a.seed)
    for it in items:
        it["split"] = split[it["person"]]
    idx = {"classes": ["background", "sclera", "iris", "pupil"], "source": "synthetic toy eyes (smoke test only)",
           "items": items}
    (out / "index.json").write_text(json.dumps(idx, indent=1))
    cnt = {s: sum(it["split"] == s for it in items) for s in ("train", "val", "test")}
    print(f"wrote {len(items)} toy eyes to {out} | split {cnt} | persons {len(split)}")


if __name__ == "__main__":
    main()
