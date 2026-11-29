#!/usr/bin/env python
"""v2 training data: MOBIUS at higher resolution + SBVPI close-ups + FFHQ faces as "no eye" examples.

  python scripts/prepare_v2.py --config configs/mobius_v2.yaml [--workers 16]

Why: MOBIUS only shows whole-eye framing and never a frame without an eye, so a model trained on it alone
fails when the iris fills the frame and paints a fake iris on skin, hair and nostrils.

  * MOBIUS   - same pairs and the SAME person split as v1 (read from the v1 index), cached with the
               longer side at v2.cache_max_side so zoomed-in crops keep real detail.
  * SBVPI    - same lab as MOBIUS, 3208x1944 close-ups. Photos with sclera + iris + pupil masks are
               fully labelled; photos with only a sclera mask are PARTIAL: sclera = 1 and every other
               pixel = data.unknown_index ("not sclera, class unknown"; the loss handles it). Split by
               person, seeded; partial photos of val/test persons are left out.
  * FFHQ     - aligned faces with both iris circles known (<ffhq_dir>/landmarks.jsonl, written by
               scripts/get_ffhq.py): every pixel is
               background except an ellipse around each eye (ignore). Training only ("face_test" kept
               apart for the false-alarm test).
Every item stores "kind" and, when known, "circle" = (cx, cy, r) of the iris in cached pixels, which
the zoom augmentation uses.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.config import load_config  # noqa: E402
from seg.data.discover import decode_mask, discover, read_any, split_by_person, walk  # noqa: E402

_G = {}


def _init(cfg):
    _G["cfg"] = cfg


def circle_of(mask: np.ndarray):
    m = (mask == 2) | (mask == 3)
    if m.sum() < 30:
        return None
    ys, xs = np.nonzero(m)
    return [float(xs.mean()), float(ys.mean()), float(np.sqrt(m.sum() / np.pi))]


def sclera_circle(mask: np.ndarray):
    """Rough iris circle from a sclera-only mask: centre of the sclera's bounding box, radius a fifth of
    its width (the iris sits between the two sclera lobes). Only used to aim zoom crops."""
    ys, xs = np.nonzero(mask == 1)
    if len(xs) < 30:
        return None
    w = xs.max() - xs.min()
    return [float((xs.max() + xs.min()) / 2), float((ys.max() + ys.min()) / 2), float(max(w / 5, 8))]


def shrink(img, mask, max_side):
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, mask


def save(cache: Path, sub: str, name: str, img_rgb, mask):
    (cache / sub / "images").mkdir(parents=True, exist_ok=True)
    (cache / sub / "masks").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(cache / sub / "images" / f"{name}.jpg"), img_rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
    cv2.imwrite(str(cache / sub / "masks" / f"{name}.png"), mask)
    return f"{sub}/images/{name}.jpg", f"{sub}/masks/{name}.png"


# ---------------------------------------------------------------- MOBIUS
def mobius_job(p):
    cfg = _G["cfg"]
    root, cache = Path(cfg["mobius"]["unpack_dir"]), Path(cfg["v2"]["cache_dir"])
    name = p["key"]
    out_m = cache / "mobius" / "masks" / f"{name}.png"
    if out_m.exists():
        mask = cv2.imread(str(out_m), cv2.IMREAD_UNCHANGED)
        im, mk = f"mobius/images/{name}.jpg", f"mobius/masks/{name}.png"
    else:
        img = read_any(root / p["image"], cv2.IMREAD_COLOR)
        mc, classes = cfg["masks"], list(cfg["data"]["classes"])
        if p["mode"] == "binary":
            mask = decode_mask({c: read_any(root / r) for c, r in p["masks"].items()}, "binary", mc, classes)
        else:
            mask = decode_mask(read_any(root / p["mask"]), p["mode"], mc, classes)
        if mask.shape[:2] != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        img, mask = shrink(img, mask, cfg["v2"]["cache_max_side"])
        im, mk = save(cache, "mobius", name, img, mask)
    return {"id": name, "image": im, "mask": mk, "person": p["person"], "meta": p["meta"], "kind": "mobius",
            "circle": circle_of(mask)}


# ---------------------------------------------------------------- SBVPI
SB_RE = re.compile(r"SBVPI/(\d+)/(\d+)([LR])_([a-z])_(\d+)(?:_([a-z]+))?\.(jpg|png)$")


def sbvpi_groups(zpath: str) -> list[dict]:
    g: dict = {}
    for n in zipfile.ZipFile(zpath).namelist():
        m = SB_RE.search(n)
        if not m:
            continue
        pid, _, eye, gaze, k, part, _ = m.groups()
        key = f"sbvpi_{pid}{eye}_{gaze}_{k}"
        d = g.setdefault(key, {"key": key, "person": f"sbvpi/{pid}", "meta": {"eye": eye, "gaze": gaze, "n": k}, "parts": {}})
        if part is None:
            d["image"] = n
        else:
            d["parts"][part] = n
    return [d for d in g.values() if "image" in d and "sclera" in d["parts"]]


def _bin(z, name):
    a = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_UNCHANGED)
    g = a if a.ndim == 2 else a[..., :3].max(-1)
    return g > 127


def sbvpi_job(d):
    cfg = _G["cfg"]
    cache = Path(cfg["v2"]["cache_dir"])
    unk = int(cfg["data"]["unknown_index"])
    full = all(k in d["parts"] for k in ("sclera", "iris", "pupil"))
    name = d["key"]
    out_m = cache / "sbvpi" / "masks" / f"{name}.png"
    if out_m.exists():
        mask = cv2.imread(str(out_m), cv2.IMREAD_UNCHANGED)
        im, mk = f"sbvpi/images/{name}.jpg", f"sbvpi/masks/{name}.png"
    else:
        z = zipfile.ZipFile(cfg["v2"]["sbvpi_zip"])
        img = cv2.imdecode(np.frombuffer(z.read(d["image"]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        mask = np.full(img.shape[:2], 0 if full else unk, np.uint8)
        for c, v in (("sclera", 1), ("iris", 2), ("pupil", 3)):  # pupil painted last
            if c in d["parts"]:
                b = _bin(z, d["parts"][c])
                if b.shape != mask.shape:
                    b = cv2.resize(b.astype(np.uint8), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                mask[b] = v
        img, mask = shrink(img, mask, cfg["v2"]["cache_max_side"])
        im, mk = save(cache, "sbvpi", name, img, mask)
    return {"id": name, "image": im, "mask": mk, "person": d["person"], "meta": d["meta"],
            "kind": "sbvpi" if full else "sbvpi_partial", "circle": circle_of(mask) if full else sclera_circle(mask)}


# ---------------------------------------------------------------- FFHQ
def ffhq_job(d):
    cfg = _G["cfg"]
    cache = Path(cfg["v2"]["cache_dir"])
    ign = int(cfg["data"]["ignore_index"])
    name = f"ffhq_{d['num']}"
    out_m = cache / "ffhq" / "masks" / f"{name}.png"
    if not out_m.exists():
        img = cv2.imread(str(Path(cfg["v2"]["ffhq_dir"]) / "img" / f"{d['num']}.jpg"), cv2.IMREAD_COLOR)
        if img is None:
            return None
        mask = np.zeros(img.shape[:2], np.uint8)
        ax = cfg["v2"]["face_eye_ignore"]  # half-axes of the ignored ellipse, in iris radii
        for cx, cy, r in d["irises"]:
            cv2.ellipse(mask, (int(cx), int(cy)), (int(ax[0] * r), int(ax[1] * r)), 0, 0, 360, ign, -1)
        img, mask = shrink(img[..., ::-1], mask, cfg["v2"]["face_max_side"])
        save(cache, "ffhq", name, img, mask)
    return {"id": name, "image": f"ffhq/images/{name}.jpg", "mask": f"ffhq/masks/{name}.png",
            "person": f"ffhq/{d['num']}", "meta": {}, "kind": "face", "circle": None,
            "split": "train" if d.get("split", "train") == "train" else "face_test"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mobius_v2.yaml")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    V = cfg["v2"]
    Path(V["cache_dir"]).mkdir(parents=True, exist_ok=True)
    items = []
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        # MOBIUS, v1 person split
        pairs, _ = discover(walk(cfg["mobius"]["unpack_dir"]), cfg["masks"])
        v1 = json.loads(Path(V["v1_index"]).read_text())
        v1_split = {it["person"]: it["split"] for it in v1["items"]}
        mob = list(pool.imap(mobius_job, pairs, chunksize=8))
        for it in mob:
            it["split"] = v1_split.get(it["person"], "train")
        print(f"MOBIUS: {len(mob)}", flush=True)
        items += mob
        # SBVPI
        groups = sbvpi_groups(V["sbvpi_zip"])
        sb = list(pool.imap(sbvpi_job, groups, chunksize=4))
        # split the persons that have fully labelled photos (so val/test get some); the rest train
        full_persons = sorted({it["person"] for it in sb if it["kind"] == "sbvpi"})
        split = split_by_person(full_persons, cfg["mobius"]["split"], cfg["mobius"]["seed"])
        for it in sb:
            s = split.get(it["person"], "train")
            it["split"] = s if it["kind"] == "sbvpi" else ("train" if s == "train" else f"partial_{s}")
        print(f"SBVPI: {Counter((it['kind'], it['split']) for it in sb)}", flush=True)
        items += sb
        # FFHQ
        sel = {}
        sp = Path(V["ffhq_dir"]) / "selection.jsonl"
        if sp.exists():
            for line in sp.read_text().splitlines():
                j = json.loads(line)
                sel[j["num"]] = j.get("split", "train")
        faces = []
        for line in (Path(V["ffhq_dir"]) / "landmarks.jsonl").read_text().splitlines():
            j = json.loads(line)
            if j.get("irises"):
                faces.append({**j, "split": sel.get(j["num"], "train")})
        faces = faces[: int(V["max_faces"])]
        ff = [it for it in pool.imap(ffhq_job, faces, chunksize=8) if it]
        print(f"FFHQ: {Counter(it['split'] for it in ff)}", flush=True)
        items += ff
    out = Path(cfg["paths"]["index"])
    rel = Path(V["cache_dir"]).resolve().relative_to(out.parent.resolve())
    for it in items:
        it["image"], it["mask"] = str(rel / it["image"]), str(rel / it["mask"])
    out.write_text(json.dumps({"classes": list(cfg["data"]["classes"]), "source": "MOBIUS + SBVPI + FFHQ (v2)",
                               "items": items}))
    cnt = Counter((it["kind"], it["split"]) for it in items)
    print(f"wrote {out}: {len(items)} items")
    for k in sorted(cnt):
        print(f"  {k[0]:14s} {k[1]:12s} {cnt[k]}")


if __name__ == "__main__":
    main()
