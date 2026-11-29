"""Resolution study: test each run on the MOBIUS test photos at full detail and at lower detail.

Low resolution = the 512x512 test frame shrunk by `factor` (area averaging) and stretched back (bilinear):
same size and labels, less detail. factor 1 = full detail (512), 2 = 256, 4 = 128, 8 = 64 px of real detail.

  python scripts/eval_res.py --config configs/mobius.yaml --runs o_full o_lowres ... --out runs/_res
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seg.config import load_config  # noqa: E402
from seg.data.dataset import SegDataset, lower_res  # noqa: E402
from eval import load_run, metrics, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mobius.yaml")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--factors", nargs="+", type=float, default=[1, 2, 4, 8])
    ap.add_argument("--out", default="runs/_res")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["data"]["lowres_factor"] = 1  # the test frames are degraded here, per factor
    dev = torch.device(a.device)
    ds = SegDataset(cfg, "test", train=False, limit=a.limit, with_sdf=False)
    raw = [ds.raw(i) for i in range(len(ds))]
    imgs, gts = [r[0] for r in raw], np.stack([r[1] for r in raw])
    S = int(cfg["data"]["img_size"])
    print(f"test images: {len(imgs)}")
    res = {"n_test": len(imgs), "factors": a.factors, "runs": {}}
    for r in a.runs:
        model, c = load_run(Path("runs") / r, dev)
        res["runs"][r] = {"train_lowres_factor": float(c["data"].get("lowres_factor", 1)), "by_factor": {}}
        for f in a.factors:
            m = metrics(predict(model, c, [lower_res(im, f) for im in imgs], dev), gts, cfg)
            keep = {k: m[k] for k in ("mIoU", "mIoU_fg", "IoU_sclera", "IoU_iris", "IoU_pupil", "mBF", "mDice_fg")}
            res["runs"][r]["by_factor"][str(f)] = keep
            print(f"{r} (trained at 1/{res['runs'][r]['train_lowres_factor']:g}) test 1/{f:g} "
                  f"({S / f:.0f} px): mIoU {keep['mIoU']:.4f} pupil {keep['IoU_pupil']:.3f} BF {keep['mBF']:.3f}", flush=True)
        del model
        torch.cuda.empty_cache() if dev.type == "cuda" else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    lines = ["| run | trained at | " + " | ".join(f"test {S / f:.0f} px" for f in a.factors) + " |",
             "|---|---|" + "---|" * len(a.factors)]
    for r, v in res["runs"].items():
        lines.append(f"| {r} | {S / v['train_lowres_factor']:.0f} px | " +
                     " | ".join(f"{v['by_factor'][str(f)]['mIoU']:.3f}" for f in a.factors) + " |")
    (out / "results.md").write_text("# Resolution study (test mIoU)\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
