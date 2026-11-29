"""MOBIUS -> cached class-index masks + resized photos + person-wise split file (index.json).

  python scripts/prepare.py --config configs/mobius.yaml [--workers 8] [--limit N]

1. Unpacks mobius.zip into mobius.unpack_dir once (skipped if already there).
2. Auto-discovers image/mask pairs (seg/data/discover.py; run scripts/inspect_masks.py first).
3. Decodes every mask to class indices with the `masks:` tables, resizes photo + mask so the longer side
   is cache_max_side (mask: nearest neighbour), writes JPG + PNG to cache_dir.
4. Splits by PERSON id (70/15/15, seeded): nobody appears in two splits. Writes paths.index.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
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


def _job(p):
    cfg = _G["cfg"]
    root, cache = Path(cfg["mobius"]["unpack_dir"]), Path(cfg["mobius"]["cache_dir"])
    mc, classes = cfg["masks"], list(cfg["data"]["classes"])
    name = p["key"]
    out_i, out_m = cache / "images" / f"{name}.jpg", cache / "masks" / f"{name}.png"
    if not (out_i.exists() and out_m.exists()):
        img = read_any(root / p["image"], cv2.IMREAD_COLOR)
        if p["mode"] == "binary":
            dec = decode_mask({c: read_any(root / r) for c, r in p["masks"].items()}, "binary", mc, classes)
        else:
            dec = decode_mask(read_any(root / p["mask"]), p["mode"], mc, classes)
        if dec.shape[:2] != img.shape[:2]:
            dec = cv2.resize(dec, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        s = cfg["mobius"]["cache_max_side"] / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            dec = cv2.resize(dec, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out_i), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(out_m), dec)
    m = cv2.imread(str(out_m), cv2.IMREAD_UNCHANGED)
    hist = np.bincount(m.ravel(), minlength=len(cfg["data"]["classes"])).tolist()
    return {"id": name, "image": f"cache/images/{name}.jpg", "mask": f"cache/masks/{name}.png",
            "person": p["person"], "meta": p["meta"], "class_px": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mobius.yaml")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    M = cfg["mobius"]
    root = Path(M["unpack_dir"])
    if not root.exists() or not any(root.iterdir()):
        print(f"unpacking {M['zip']} -> {root}")
        root.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(M["zip"]).extractall(root)
    pairs, stats = discover(walk(str(root)), cfg["masks"])
    print(f"discovery: {stats}")
    if not pairs:
        sys.exit("no image/mask pairs: run scripts/inspect_masks.py and fix `masks:` in the config")
    pairs = pairs[:a.limit]
    cache = Path(M["cache_dir"])
    (cache / "images").mkdir(parents=True, exist_ok=True)
    (cache / "masks").mkdir(parents=True, exist_ok=True)
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        items = []
        for k, it in enumerate(pool.imap(_job, pairs, chunksize=8)):
            items.append(it)
            if k % 500 == 0:
                print(f"  {k}/{len(pairs)}", flush=True)
    split = split_by_person([it["person"] for it in items], M["split"], M["seed"])
    for it in items:
        it["split"] = split[it["person"]]
    idx_path = Path(cfg["paths"]["index"])
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    # paths in index.json are relative to its folder; cache_dir must sit next to it (default config does)
    rel = Path(M["cache_dir"]).resolve().relative_to(idx_path.parent.resolve())
    for it in items:
        it["image"] = str(rel / "images" / Path(it["image"]).name)
        it["mask"] = str(rel / "masks" / Path(it["mask"]).name)
    idx = {"classes": list(cfg["data"]["classes"]), "source": f"MOBIUS ({M['zip']})", "items": items,
           "discovery": stats}
    idx_path.write_text(json.dumps(idx))
    cnt = {s: sum(it["split"] == s for it in items) for s in ("train", "val", "test")}
    tot = np.sum([it["class_px"] for it in items], 0)
    print(f"wrote {idx_path}: {len(items)} pairs, {len(split)} persons, split {cnt}")
    print("class pixel share: " + ", ".join(f"{c} {v / tot.sum():.1%}" for c, v in zip(cfg["data"]["classes"], tot)))


if __name__ == "__main__":
    main()
