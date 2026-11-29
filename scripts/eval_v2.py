#!/usr/bin/env python
"""Compare runs on the v2 test sets: whole-photo framing (as v1), iris-filling close-ups, SBVPI, and faces.

  python scripts/eval_v2.py --config configs/mobius_v2.yaml --runs b_segformer o_full --out runs/_final_v2

Test sets (persons never seen in training):
  mobius_full       MOBIUS test, whole photo letterboxed (the main test, same 381 photos)
  mobius_zoom30/45  the same photos cut around the iris so its radius is 30% / 45% of the frame
  sbvpi_full/zoom45 fully labelled SBVPI test photos, whole and close-up
  faces             FFHQ faces never used in training, whole photo and 3 random windows each; eyes are
                    ignored, so every pixel predicted as sclera/iris/pupil is a false alarm
Writes results.json, results.md and examples.png into --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval import PALETTE, load_run, predict  # noqa: E402
from seg.config import load_config  # noqa: E402
from seg.data.dataset import fit_square, load_index, place, read_pair  # noqa: E402
from seg.metrics import SegMeter  # noqa: E402


def build_sets(cfg, limit=None):
    idx = load_index(cfg["paths"]["index"])
    S, ign = int(cfg["data"]["img_size"]), int(cfg["data"]["ignore_index"])
    sel = lambda kind, split: [it for it in idx["items"] if it["kind"] == kind and it["split"] == split][:limit]  # noqa: E731
    sets = {}

    def framed(items, rf):
        out = []
        for it in items:
            img, m = read_pair(idx["root"], it)
            if rf is None:
                out.append(fit_square(img, m, S, ign))
            elif it.get("circle"):
                cx, cy, r = it["circle"]
                out.append(place(img, m, S, ign, (cx, cy), rf * S / r, 0.0, (S / 2, S / 2)))
        return out

    mob, sb = sel("mobius", "test"), sel("sbvpi", "test")
    sets["mobius_full"] = framed(mob, None)
    sets["mobius_zoom30"] = framed(mob, 0.30)
    sets["mobius_zoom45"] = framed(mob, 0.45)
    if sb:
        sets["sbvpi_full"] = framed(sb, None)
        sets["sbvpi_zoom45"] = framed(sb, 0.45)
    faces = []
    rng = np.random.default_rng(0)
    for it in sel("face", "face_test"):
        img, m = read_pair(idx["root"], it)
        faces.append(fit_square(img, m, S, ign))
        h, w = m.shape
        for _ in range(3):
            side = rng.uniform(0.25, 0.7) * min(h, w)
            c = (rng.uniform(side / 2, w - side / 2), rng.uniform(side / 2, h - side / 2))
            faces.append(place(img, m, S, ign, c, S / side, 0.0, (S / 2, S / 2)))
    if faces:
        sets["faces"] = faces
    return sets


def score(preds, pairs, classes, ign, tol):
    if all((m[m != ign] == 0).all() for _, m in pairs):  # faces: no eye labels -> false alarms only
        fa = [float(((p > 0) & (m == 0)).sum() / max((m == 0).sum(), 1)) for p, (_, m) in zip(preds, pairs)]
        eyeish = [float((np.isin(p, [2, 3]) & (m == 0)).mean()) for p, (_, m) in zip(preds, pairs)]
        return {"false_px_share": float(np.mean(fa)), "frames_with_false_iris": float(np.mean([e > 0.002 for e in eyeish])),
                "n": len(pairs)}
    meter = SegMeter(classes, ign, tol)
    for p, (_, m) in zip(preds, pairs):
        meter.update(p, m)
    r = meter.result()
    return {k: r[k] for k in ("mIoU", "mIoU_fg", "IoU_sclera", "IoU_iris", "IoU_pupil", "mBF", "centre_err_iris_rel") if k in r} | {"n": len(pairs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mobius_v2.yaml")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="runs/_eval_v2")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    classes, ign, tol = list(cfg["data"]["classes"]), int(cfg["data"]["ignore_index"]), int(cfg["eval"]["boundary_tol"])
    sets = build_sets(cfg, a.limit)
    print({k: len(v) for k, v in sets.items()}, flush=True)
    res, examples = {}, {}
    for rn in a.runs:
        model, rcfg = load_run(Path(cfg["paths"]["runs"]) / rn, dev)
        res[rn] = {}
        for sname, pairs in sets.items():
            preds = predict(model, rcfg, [im for im, _ in pairs], dev)
            res[rn][sname] = score(list(preds), pairs, classes, ign, tol)
            examples[(rn, sname)] = preds[:6]
            print(rn, sname, res[rn][sname], flush=True)
        del model
    (out / "results.json").write_text(json.dumps(res, indent=1))

    lines = ["# v2 evaluation (test persons only)", "",
             "| test set | run | n | mIoU | IoU sclera | IoU iris | IoU pupil | mean BF | iris centre err (r) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for sname in sets:
        if sname == "faces":
            continue
        for rn in a.runs:
            r = res[rn][sname]
            lines.append(f"| {sname} | {rn} | {r['n']} | {r['mIoU']:.3f} | {r['IoU_sclera']:.3f} | {r['IoU_iris']:.3f} | "
                         f"{r['IoU_pupil']:.3f} | {r['mBF']:.3f} | {r.get('centre_err_iris_rel', float('nan')):.3f} |")
    if "faces" in sets:
        lines += ["", "| faces (no eye labelled) | run | n frames | false eye pixels (share of background) | frames with a false iris/pupil patch |",
                  "|---|---|---|---|---|"]
        for rn in a.runs:
            r = res[rn]["faces"]
            lines.append(f"| faces | {rn} | {r['n']} | {r['false_px_share']:.4f} | {r['frames_with_false_iris']:.1%} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    shown = [s for s in ("mobius_full", "mobius_zoom45", "sbvpi_zoom45", "faces") if s in sets]
    fig, ax = plt.subplots(len(shown) * 2, 2 + len(a.runs), figsize=(3 * (2 + len(a.runs)), 3 * 2 * len(shown)))
    for i, s in enumerate(shown):
        for j in range(2):
            row = ax[2 * i + j]
            k = j if s != "faces" else 1 + 4 * j  # faces: show a window, not only whole photos
            k = min(k, len(sets[s]) - 1)
            im, m = sets[s][k]
            row[0].imshow(im)
            row[0].set_title(f"{s} #{k}", fontsize=8)
            row[1].imshow(PALETTE[np.where(m == ign, 0, m)] if s != "faces" else im)
            row[1].set_title("ground truth" if s != "faces" else "(no eye labels)", fontsize=8)
            for c, rn in enumerate(a.runs):
                model_pred = examples.get((rn, s))
                p = model_pred[k] if model_pred is not None and k < len(model_pred) else None
                if p is None:
                    model, rcfg = load_run(Path(cfg["paths"]["runs"]) / rn, dev)
                    p = predict(model, rcfg, [im], dev)[0]
                row[2 + c].imshow(PALETTE[p])
                row[2 + c].set_title(rn, fontsize=8)
            for x in row:
                x.axis("off")
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=80)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
