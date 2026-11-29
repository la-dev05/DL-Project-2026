"""Evaluate trained runs on the MOBIUS test split: metrics, camera-effect robustness sweep, speed, figures.

  python eval.py --config configs/mobius.yaml --runs b_unet b_ritnet b_segformer o_base o_sim o_full --out runs/_final
  options: --limit N (test images)  --no_robust  --device cuda

Writes into --out: results.json, results.md, robustness.csv, robustness.png, qualitative.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg.config import load_config  # noqa: E402
from seg.data.dataset import SegDataset, to_tensor  # noqa: E402
from seg.metrics import SegMeter  # noqa: E402
from seg.models import build_model, n_params, seg_logits  # noqa: E402
from seg.camera_aug import CameraAug  # noqa: E402

PALETTE = np.array([[0, 0, 0], [230, 60, 60], [60, 200, 90], [60, 110, 240], [240, 200, 40], [200, 80, 220]], np.uint8)


def load_run(run_dir: Path, dev):
    cfg = load_config(run_dir / "config.yaml")
    model, info = build_model(cfg, load_checkpoint=False)
    ck = torch.load(run_dir / ("best.pt" if (run_dir / "best.pt").exists() else "last.pt"), map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    return model, cfg


def label(cfg) -> str:
    nm = cfg["model"]["name"]
    if nm == "unet":
        return "U-Net (Ronneberger 2015, from scratch)"
    if nm == "ritnet":
        return "RITnet (Chaudhary 2019)"
    if nm == "segformer":
        return "SegFormer " + (cfg["model"].get("segformer") or {}).get("variant", "nvidia/mit-b3").split("/")[-1] + " (Xie 2021)"
    if nm == "encunet":
        return "Ours: " + (cfg["model"].get("encunet") or {}).get("encoder", "convnext_tiny").split(".")[0] + " + U-Net decoder"
    return nm


@torch.no_grad()
def predict(model, cfg, imgs_u8: list, dev, bs=8) -> np.ndarray:
    out = []
    for i in range(0, len(imgs_u8), bs):
        x = torch.stack([to_tensor(im) for im in imgs_u8[i:i + bs]]).to(dev)
        out.append(seg_logits(model, x).argmax(1).cpu().numpy())
    return np.concatenate(out)


def metrics(pred, gts, cfg) -> dict:
    m = SegMeter(cfg["data"]["classes"], cfg["data"]["ignore_index"], cfg["eval"]["boundary_tol"])
    for p, g in zip(pred, gts):
        m.update(p, g)
    return m.result()


def colorize(mask, ignore=255):
    out = PALETTE[np.clip(mask, 0, len(PALETTE) - 1)]
    out[mask == ignore] = 128
    return out


@torch.no_grad()
def speed(model, cfg, size, threads, n=10) -> float:
    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    m = model.to("cpu").eval()
    x = torch.rand(1, 3, size, size)
    f = lambda: m(x)  # noqa: E731
    for _ in range(3):
        f()
    t = time.perf_counter()
    for _ in range(n):
        f()
    torch.set_num_threads(old)
    return (time.perf_counter() - t) / n * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/toy.yaml", help="data + eval settings (test split, robustness)")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no_robust", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dev = torch.device(args.device)
    out = Path(args.out or Path(cfg["paths"]["runs"]) / "_eval")
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for r in args.runs:
        d = Path(r) if Path(r).exists() else Path(cfg["paths"]["runs"]) / r
        runs[d.name] = load_run(d, dev)
        print(f"loaded {d.name}: {label(runs[d.name][1])}")

    ds = SegDataset(cfg, "test", train=False, limit=args.limit, with_sdf=False)
    raw = [ds.raw(i) for i in range(len(ds))]
    imgs, gts = [r[0] for r in raw], np.stack([r[1] for r in raw])
    print(f"test images: {len(imgs)} at {cfg['data']['img_size']} px")
    res = {"n_test": len(imgs), "img_size": cfg["data"]["img_size"], "index": cfg["paths"]["index"], "runs": {}}

    # ---- clean test metrics, params, speed
    preds = {}
    for name, (m, c) in runs.items():
        preds[name] = predict(m, c, imgs, dev)
        r = metrics(preds[name], gts, cfg)
        r["label"] = label(c)
        r["params_M"] = n_params(m) / 1e6
        r["cpu_ms_seg"] = speed(m, c, cfg["eval"]["speed_size"], cfg["eval"]["speed_threads"])
        m.to(dev)
        res["runs"][name] = r
        print(f"{name}: mIoU {r['mIoU']:.4f} fg {r['mIoU_fg']:.4f} BF {r['mBF']:.3f} iris-centre err {r['centre_err_iris_px']:.2f}px "
              f"| {r['params_M']:.2f}M | {r['cpu_ms_seg']:.1f} ms")

    # ---- robustness sweep: same degraded images (fixed seeds) for every model
    rob_rows = []
    if not args.no_robust:
        sim = CameraAug(cfg, list(cfg["data"]["classes"]), int(cfg["data"]["ignore_index"]))
        rc = cfg["eval"]["robustness"]
        for ki, kind in enumerate(rc["kinds"]):
            for L in rc["levels"]:
                deg = [sim.degrade(im, g, kind, L, rc["seed"] + 1000 * i + 100 * ki + L) for i, (im, g) in enumerate(zip(imgs, gts))]
                di, dg = [d[0] for d in deg], np.stack([d[1] for d in deg])
                if L == 3 or (L == max(rc["levels"]) and 3 not in rc["levels"]):
                    res.setdefault("_examples", {})[kind] = (di[0], L)
                for name, (m, c) in runs.items():
                    r = metrics(predict(m, c, di, dev), dg, cfg)
                    rob_rows.append({"run": name, "kind": kind, "level": L, "mIoU": r["mIoU"], "mIoU_fg": r["mIoU_fg"],
                                     "mBF": r["mBF"], "IoU_pupil": r.get("IoU_pupil", float("nan"))})
                print(f"  robustness {kind} L{L}: " + " ".join(f"{row['run']}={row['mIoU']:.3f}" for row in rob_rows[-len(runs):]))
        with open(out / "robustness.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rob_rows[0]))
            w.writeheader()
            w.writerows(rob_rows)
        kinds = rc["kinds"]
        fig, axs = plt.subplots(1, len(kinds), figsize=(3.2 * len(kinds), 3.2), sharey=True)
        for ax, kind in zip(np.atleast_1d(axs), kinds):
            for name in runs:
                pts = [(r["level"], r["mIoU"]) for r in rob_rows if r["run"] == name and r["kind"] == kind]
                ax.plot(*zip(*pts), marker="o", label=name)
            ax.set_title(kind)
            ax.set_xlabel("severity level")
            ax.grid(alpha=0.3)
        np.atleast_1d(axs)[0].set_ylabel("test mIoU")
        np.atleast_1d(axs)[-1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "robustness.png", dpi=130)
        plt.close(fig)
        res["robustness"] = rob_rows

    # ---- qualitative grid: image | GT | each run (clean rows + one degraded row per kind)
    examples = [(imgs[i], gts[i], f"test #{i}") for i in range(min(3, len(imgs)))]
    for kind, (im, L) in res.pop("_examples", {}).items():
        examples.append((im, gts[0], f"#0 {kind} L{L}"))
    cols = 2 + len(runs)
    fig, axs = plt.subplots(len(examples), cols, figsize=(2.2 * cols, 2.2 * len(examples)), squeeze=False)
    for r_i, (im, g, title) in enumerate(examples):
        panels = [(im, title), (colorize(g), "ground truth")]
        for name, (m, c) in runs.items():
            panels.append((colorize(predict(m, c, [im], dev)[0]), name))
        for c_i, (p, t) in enumerate(panels):
            axs[r_i, c_i].imshow(p)
            axs[r_i, c_i].set_title(t, fontsize=7)
            axs[r_i, c_i].axis("off")
    fig.tight_layout()
    fig.savefig(out / "qualitative.png", dpi=120)
    plt.close(fig)

    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    write_md(out, res, cfg)
    print(f"wrote {out}")


def write_md(out, res, cfg):
    L = [f"# Evaluation ({res['n_test']} test images, {res['img_size']} px, index {res['index']})", ""]
    L += ["| run | model | mIoU | fg mIoU | IoU sclera | IoU iris | IoU pupil | mean BF | iris centre err (px) | params (M) | CPU ms (1 thread) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res["runs"].items():
        L.append(f"| {n} | {r['label']} | {r['mIoU']:.4f} | {r['mIoU_fg']:.4f} | {r.get('IoU_sclera', float('nan')):.4f} | "
                 f"{r.get('IoU_iris', float('nan')):.4f} | {r.get('IoU_pupil', float('nan')):.4f} | {r['mBF']:.3f} | "
                 f"{r['centre_err_iris_px']:.2f} | {r['params_M']:.2f} | {r['cpu_ms_seg']:.1f} |")
    if res.get("robustness"):
        L += ["", "## Robustness (test mIoU by degradation level)", ""]
        lv = sorted({r["level"] for r in res["robustness"]})
        L += ["| run | kind | " + " | ".join(f"L{x}" for x in lv) + " |", "|---|---|" + "---|" * len(lv)]
        for n in res["runs"]:
            for k in cfg["eval"]["robustness"]["kinds"]:
                v = {r["level"]: r["mIoU"] for r in res["robustness"] if r["run"] == n and r["kind"] == k}
                L.append(f"| {n} | {k} | " + " | ".join(f"{v[x]:.3f}" for x in lv) + " |")
    (out / "results.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
