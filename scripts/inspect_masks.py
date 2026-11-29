"""Look inside the MOBIUS archive (or an unpacked folder) BEFORE training, to confirm the mask format.

  python scripts/inspect_masks.py --config configs/mobius.yaml                 # reads mobius.zip from the config
  python scripts/inspect_masks.py --config configs/mobius.yaml --dir /path/to/unpacked
  python scripts/inspect_masks.py --config configs/mobius.yaml --save_examples runs/_inspect

Prints: folder tree with file counts and extensions, example names, what the auto-discovery pairs up,
and for a sample of masks: size, channels, the most common values / colours, and the class histogram
the CURRENT config would produce. If the colours or keywords do not match, edit `masks:` in
configs/mobius.yaml and run this again. Nothing is written unless --save_examples is given.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.config import load_config  # noqa: E402
from seg.data.discover import decode_mask, discover, read_any, walk  # noqa: E402


class Source:
    def __init__(self, zip_path=None, root=None):
        self.z = zipfile.ZipFile(zip_path) if zip_path else None
        self.root = Path(root) if root else None
        self.files = [n for n in self.z.namelist() if not n.endswith("/")] if self.z else walk(str(self.root))

    def read(self, rel, flags=cv2.IMREAD_UNCHANGED):
        return read_any(self.z.read(rel) if self.z else self.root / rel, flags)


def tree(files, depth=4, examples=3):
    dirs = defaultdict(list)
    for f in files:
        p = Path(f)
        dirs[str(p.parent) if len(p.parts) <= depth + 1 else str(Path(*p.parts[:depth])) + "/..."].append(p)
    print(f"\n== folder tree ({len(files)} files, {len(dirs)} folders shown to depth {depth})")
    for d in sorted(dirs)[:80]:
        ps = dirs[d]
        ext = Counter(p.suffix.lower() for p in ps)
        print(f"  {d or '.'}: {len(ps)} files {dict(ext.most_common(4))}  e.g. {', '.join(p.name for p in ps[:examples])}")
    if len(dirs) > 80:
        print(f"  ... {len(dirs) - 80} more folders")


def describe(a: np.ndarray) -> str:
    if a.ndim == 2:
        v, c = np.unique(a, return_counts=True)
        top = sorted(zip(c, v), reverse=True)[:10]
        return f"1-channel {a.shape} {a.dtype}; {len(v)} values; top: " + ", ".join(f"{int(x)}:{n / a.size:.1%}" for n, x in top)
    flat = a.reshape(-1, a.shape[2])
    cols, cnt = np.unique(flat, axis=0, return_counts=True)
    top = np.argsort(-cnt)[:10]
    return (f"{a.shape[2]}-channel {a.shape[:2]} {a.dtype}; {len(cols)} colours; top: "
            + ", ".join(f"{tuple(int(x) for x in cols[i])}:{cnt[i] / len(flat):.1%}" for i in top))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mobius.yaml")
    ap.add_argument("--zip", default=None)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--save_examples", default=None, help="folder for image | mask | decoded-class previews")
    a = ap.parse_args()
    cfg = load_config(a.config)
    mc, classes = cfg["masks"], list(cfg["data"]["classes"])
    if a.dir:
        src = Source(root=a.dir)
    else:
        zp = a.zip or cfg["mobius"]["zip"]
        unp = Path(cfg["mobius"]["unpack_dir"])
        src = Source(zip_path=zp) if Path(zp).exists() else Source(root=unp)
    print(f"source: {src.z.filename if src.z else src.root}")
    tree(src.files)

    pairs, stats = discover(src.files, mc)
    print(f"\n== auto-discovery with the current config: {stats}")
    if not pairs:
        print("NO image/mask pairs found. Look at the tree above: which folders hold masks? Add their words to "
              "masks.mask_keywords (and binary_keywords for per-class masks) in configs/mobius.yaml.")
        return
    persons = Counter(p["person"] for p in pairs)
    print(f"   {len(persons)} persons; images per person min {min(persons.values())} max {max(persons.values())}")
    print(f"   example pair: {pairs[0]}")

    rng = np.random.default_rng(0)
    pick = [pairs[i] for i in rng.choice(len(pairs), min(a.samples, len(pairs)), replace=False)]
    total = np.zeros(len(classes), np.int64)
    if a.save_examples:
        Path(a.save_examples).mkdir(parents=True, exist_ok=True)
    pal = np.array([[0, 0, 0], [230, 60, 60], [60, 200, 90], [60, 110, 240], [240, 200, 40], [200, 80, 220]], np.uint8)
    print(f"\n== {len(pick)} sample masks")
    for p in pick:
        img = src.read(p["image"], cv2.IMREAD_COLOR)
        if p["mode"] == "binary":
            arrs = {c: src.read(r) for c, r in p["masks"].items()}
            for c, arr in arrs.items():
                print(f"  {p['masks'][c]} [{c}]: {describe(arr)}")
            dec = decode_mask(arrs, "binary", mc, classes)
        else:
            arr = src.read(p["mask"])
            print(f"  {p['mask']}: {describe(arr)}")
            dec = decode_mask(arr, p["mode"], mc, classes)
        h = np.bincount(dec.ravel(), minlength=len(classes))
        total += h
        same = img.shape[:2] == dec.shape[:2]
        print(f"     image {p['image']} {img.shape} {'(same size)' if same else '(SIZE DIFFERS - will be resized)'} -> classes "
              + ", ".join(f"{classes[i]} {h[i] / h.sum():.1%}" for i in range(len(classes))))
        if a.save_examples:
            if not same:
                dec = cv2.resize(dec, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            sc = 400 / max(img.shape[:2])
            row = np.concatenate([cv2.resize(img, None, fx=sc, fy=sc), cv2.resize(pal[dec], None, fx=sc, fy=sc,
                                                                                interpolation=cv2.INTER_NEAREST)], 1)
            cv2.imwrite(str(Path(a.save_examples) / f"{p['key']}.jpg"), row[..., ::-1])
    print("\n== decoded class share over the samples: " + ", ".join(f"{classes[i]} {total[i] / total.sum():.1%}" for i in range(len(classes))))
    print("Check: sclera, iris and pupil should all be > 0 and look plausible (pupil < iris). If one class is 0%,"
          " the colour table / keywords in configs/mobius.yaml do not match the data.")


if __name__ == "__main__":
    main()
