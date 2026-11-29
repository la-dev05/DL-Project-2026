"""Train one segmentation model.

  python train.py --config configs/toy.yaml --name smoke --set model.name=encunet
  python train.py --config configs/mobius.yaml    --name o_base --epochs 40 --set model.name=encunet aug.sim.enabled=false
  python train.py --config configs/mobius_v2.yaml --name o_full --epochs 20 --set model.name=encunet aug.sim.enabled=true

Every run in the report is listed in hpc/final.slurm. Resumes from runs/<name>/last.pt.
Writes log.csv + log.jsonl, best.pt (best validation mIoU) and DONE when finished.
Stops after train.max_hours so a time-limited job can be submitted again and continue.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seg.config import load_config  # noqa: E402
from seg.data.dataset import SegDataset  # noqa: E402
from seg.losses import SegLoss  # noqa: E402
from seg.metrics import SegMeter  # noqa: E402
from seg.models import build_model, n_params, seg_logits  # noqa: E402


def pick_device(want: str) -> torch.device:
    if want == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(want)


def seed_all(seed: int, deterministic: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def worker_init(wid):
    s = torch.initial_seed() % (1 << 32)
    np.random.seed(s)
    random.seed(s)


def lr_factor(step, total, warm):
    """Linear warm-up, then cosine decay to 0."""
    if step < warm:
        return (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


@torch.no_grad()
def evaluate_seg(model, loader, cfg, dev) -> dict:
    model.eval()
    meter = SegMeter(cfg["data"]["classes"], cfg["data"]["ignore_index"], cfg["eval"]["boundary_tol"])
    for b in loader:
        pred = seg_logits(model, b["image"].to(dev)).argmax(1).cpu().numpy()
        for p, g in zip(pred, b["mask"].numpy()):
            meter.update(p, g)
    return meter.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/toy.yaml")
    ap.add_argument("--name", required=True, help="run name (folder under paths.runs)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--init", default=None, help="start from this checkpoint (fine-tune), unless resuming")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. model.name=segformer aug.sim.enabled=false")
    ap.add_argument("--limit", type=int, default=None, help="use only N images per split (quick tests)")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    out = Path(cfg["paths"]["runs"]) / args.name
    out.mkdir(parents=True, exist_ok=True)
    T = cfg["train"]
    seed_all(T["seed"], T.get("deterministic", False))
    dev = pick_device(T["device"])
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 4))))

    model, info = build_model(cfg)
    model = model.to(dev)
    print(f"model {cfg['model']['name']}: {n_params(model) / 1e6:.2f} M params | device {dev} | run {out}")
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    (out / "model_info.json").write_text(json.dumps({**info, "n_params": n_params(model)}, indent=1, default=str))

    tr = SegDataset(cfg, "train", train=True, limit=args.limit)
    va = SegDataset(cfg, "val", train=False, limit=args.limit, with_sdf=False)
    print(f"images: train {len(tr)} | val {len(va)} | camera effects {'on' if tr.sim else 'off'}")
    nw = int(cfg["data"]["workers"])
    g = torch.Generator()
    g.manual_seed(T["seed"])
    tl = DataLoader(tr, batch_size=T["batch_size"], shuffle=True, num_workers=nw, drop_last=len(tr) > T["batch_size"],
                    pin_memory=dev.type == "cuda", worker_init_fn=worker_init, generator=g)
    vl = DataLoader(va, batch_size=T["batch_size"], shuffle=False, num_workers=nw)

    # a pretrained encoder learns slower than the new decoder (standard fine-tuning)
    enc_pref = getattr(type(model), "encoder_prefixes", ())
    params = [(n_, p) for n_, p in model.named_parameters() if p.requires_grad]
    enc = [p for n_, p in params if enc_pref and n_.startswith(enc_pref)]
    new = [p for n_, p in params if not (enc_pref and n_.startswith(enc_pref))]
    groups = [{"params": new, "lr": T["lr"]}]
    if enc:
        groups.append({"params": enc, "lr": T["lr"] * float(T.get("encoder_lr_mult", 0.1))})
    print("lr groups: " + ", ".join(f"{sum(p.numel() for p in gg['params']) / 1e6:.2f} M @ {gg['lr']:.1e}" for gg in groups))
    opt = torch.optim.AdamW(groups, weight_decay=T["weight_decay"])
    base_lrs = [gg["lr"] for gg in opt.param_groups]
    use_amp = bool(T["amp"]) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = SegLoss(cfg)
    E = int(T["epochs"])
    spe = max(1, len(tl))
    total, warm = E * spe, int(T["warmup_epochs"] * spe)

    start, best, step = 0, -1e9, 0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, best, step = ck["epoch"] + 1, ck["best"], ck["step"]
        print(f"resumed from epoch {start} (best val mIoU {best:.4f})")
    elif args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev, weights_only=False)["model"])
        print(f"initialised from {args.init}")
    if start >= E:
        print("already finished")
        (out / "DONE").touch()
        return

    t0 = time.time()
    csv_path, jl_path = out / "log.csv", out / "log.jsonl"
    for ep in range(start, E):
        tr.epoch = ep
        model.train()
        sums, n = {}, 0
        te = time.time()
        for b in tl:
            f = lr_factor(step, total, warm)
            for gg, lr in zip(opt.param_groups, base_lrs):
                gg["lr"] = lr * f
            b = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = seg_logits(model, b["image"])
            loss, parts = loss_fn(logits, b, ep)
            if not torch.isfinite(loss):
                print(f"non-finite loss at step {step}; batch skipped", flush=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for gg in opt.param_groups for p in gg["params"]], 5.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            n += 1
            sums["loss"] = sums.get("loss", 0) + float(loss.detach())
            for k, v in parts.items():
                sums[f"seg_{k}"] = sums.get(f"seg_{k}", 0) + v
        tr_log = {k: v / max(n, 1) for k, v in sums.items()}
        val = evaluate_seg(model, vl, cfg, dev)
        score = val["mIoU"]
        is_best = score > best
        best = max(best, score)
        row = {"epoch": ep, "lr": opt.param_groups[0]["lr"], "time_s": round(time.time() - te, 1),
               **{f"train_{k}": round(v, 5) for k, v in tr_log.items()},
               **{f"val_{k}": round(v, 5) for k, v in val.items()},
               "score": round(score, 5), "best_score": round(best, 5)}
        print(f"ep {ep + 1}/{E} loss {tr_log.get('loss', 0):.4f} | val mIoU {val['mIoU']:.4f} "
              f"(fg {val['mIoU_fg']:.4f}, BF {val['mBF']:.3f}) | {row['time_s']}s{' *best' if is_best else ''}", flush=True)
        with open(jl_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        new_file = not csv_path.exists()
        with open(csv_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row), extrasaction="ignore")
            if new_file:
                w.writeheader()
            w.writerow(row)
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "epoch": ep,
              "best": best, "step": step}
        if is_best:
            torch.save({"model": model.state_dict(), "epoch": ep, "val": val}, out / "best.pt")
        torch.save(ck, out / "last.pt.tmp")
        os.replace(out / "last.pt.tmp", out / "last.pt")
        if (time.time() - t0) / 3600 > T["max_hours"] and ep + 1 < E:
            print(f"time limit reached after epoch {ep + 1}: run the same command again to resume")
            return
    (out / "DONE").touch()
    print(f"done. best val mIoU {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
