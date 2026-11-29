#!/usr/bin/env python
"""FFHQ face photos for the "no eye" examples, with both iris circles found by MediaPipe.

  python scripts/get_ffhq.py select  --out $DATA_ROOT/ffhq      # pick faces (FFHQ-Aging labels) -> selection.jsonl
  python scripts/get_ffhq.py fetch   --out $DATA_ROOT/ffhq      # download only those images -> img/NNNNN.jpg
  python scripts/get_ffhq.py irises  --out $DATA_ROOT/ffhq --model face_landmarker.task   # -> landmarks.jsonl

Selection (FFHQ-Aging per-image labels): roughly frontal (|yaw|, |pitch| <= 15 deg), both eyes visible
(occlusion < 0.3), age >= 7; 2000 faces with ordinary glasses and 1500 without (sunglasses are skipped),
seed 0. Split by image number (FFHQ has one image per person): about 80% train, the rest is kept apart
as the no-eye test set (scripts/prepare_v2.py calls it "face_test").

Iris circles: MediaPipe Face Landmarker returns 478 points; 468-472 and 473-477 are the two irises
(centre + 4 ring points). Radius = mean centre-to-ring distance. prepare_v2.py marks an ellipse around
each eye as "ignore" and labels every other pixel background. Faces are processed in file-name order and
prepare_v2.py uses the first `v2.max_faces` with both irises found.

MediaPipe pins its own numpy/OpenCV versions, so `irises` is best run in a separate small venv:
  python -m venv ~/envs/mp && ~/envs/mp/bin/pip install mediapipe
  wget https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

FFHQ images: CC BY-NC-SA 4.0 (Karras et al. 2019). FFHQ-Aging labels: CC BY-NC-SA (Or-El et al. 2020).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

LABELS_URL = "https://raw.githubusercontent.com/royorel/FFHQ-Aging-Dataset/master/ffhq_aging_labels.csv"
ZIPS = [("https://huggingface.co/datasets/Iceclear/FFHQ-HQ1024/resolve/main/FFHQ-1024-1.zip", "FFHQ-1024-1", 0, 33669),
        ("https://huggingface.co/datasets/Iceclear/FFHQ-HQ1024/resolve/main/FFHQ-1024-2.zip", "FFHQ-1024-2", 33670, 69999)]


def select(out: Path, n_glasses: int = 2000, n_plain: int = 1500, seed: int = 0) -> None:
    rows = list(csv.DictReader(io.StringIO(urllib.request.urlopen(LABELS_URL, timeout=60).read().decode())))
    ok = lambda r: (abs(float(r["head_yaw"])) <= 15 and abs(float(r["head_pitch"])) <= 15  # noqa: E731
                    and float(r["left_eye_occluded"]) < 0.3 and float(r["right_eye_occluded"]) < 0.3
                    and r["age_group"] not in ("0-2", "3-6"))
    rng = random.Random(seed)
    g = [r for r in rows if r["glasses"] == "Normal" and ok(r)]
    n = [r for r in rows if r["glasses"] == "None" and ok(r)]
    pick = rng.sample(g, min(n_glasses, len(g))) + rng.sample(n, min(n_plain, len(n)))
    sel = []
    for r in pick:
        k = int(r["image_number"])
        h = (k * 2654435761) % 100  # split by image number
        sel.append({"num": k, "glasses": r["glasses"] == "Normal",
                    "split": "train" if h < 80 else ("val" if h < 90 else "test")})
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.jsonl").write_text("\n".join(json.dumps(s) for s in sel) + "\n")
    print(f"selected {len(sel)} faces ({sum(s['glasses'] for s in sel)} with glasses) -> {out / 'selection.jsonl'}")


def fetch(out: Path, threads: int = 8) -> None:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading

    from PIL import Image
    from remotezip import RemoteZip

    sel = [json.loads(line) for line in (out / "selection.jsonl").read_text().splitlines() if line.strip()]
    (out / "img").mkdir(parents=True, exist_ok=True)
    todo = [s for s in sel if not (out / "img" / f"{s['num']:05d}.jpg").exists()]
    print(f"{len(sel)} selected, {len(todo)} to download")
    local = threading.local()

    def get(s):
        url, folder, _, _ = next(z for z in ZIPS if z[2] <= s["num"] <= z[3])
        for attempt in range(5):
            try:
                if getattr(local, "url", None) != url:
                    local.z, local.url = RemoteZip(url), url
                data = local.z.read(f"{folder}/{s['num']:05d}.png")
                Image.open(io.BytesIO(data)).convert("RGB").save(out / "img" / f"{s['num']:05d}.jpg", quality=95)
                return None
            except Exception as e:  # network hiccup: reconnect and retry
                local.url = None
                if attempt == 4:
                    return f"{s['num']}: {str(e)[:100]}"
                time.sleep(5 * (attempt + 1))

    with ThreadPoolExecutor(threads) as ex:
        for i, f in enumerate(as_completed([ex.submit(get, s) for s in todo])):
            if f.result():
                print("skip", f.result())
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)


def irises(out: Path, model: str) -> None:
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    path = out / "landmarks.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["num"] for line in path.read_text().splitlines() if line.strip()}
    det = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=model), num_faces=1))
    files = sorted((out / "img").glob("*.jpg"))
    n_ok = 0
    with open(path, "a") as fo:
        for i, f in enumerate(files):
            num = int(f.stem)
            if num in done:
                continue
            img = mp.Image.create_from_file(str(f))
            res = det.detect(img)
            rec = {"num": num, "irises": []}
            if res.face_landmarks and len(res.face_landmarks[0]) >= 478:
                L = res.face_landmarks[0]
                W, H = img.width, img.height
                for c, ring in ((468, (469, 470, 471, 472)), (473, (474, 475, 476, 477))):
                    cx, cy = L[c].x * W, L[c].y * H
                    r = float(np.mean([np.hypot(L[j].x * W - cx, L[j].y * H - cy) for j in ring]))
                    rec["irises"].append([float(cx), float(cy), r])
                n_ok += 1
            fo.write(json.dumps(rec) + "\n")
            if i % 500 == 0:
                print(f"{i}/{len(files)} done, {n_ok} with both irises", flush=True)
    print(f"done: {n_ok} faces with irises -> {path}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "fetch", "irises"])
    ap.add_argument("--out", required=True, help="folder for selection.jsonl, img/ and landmarks.jsonl")
    ap.add_argument("--model", help="MediaPipe face_landmarker.task (irises step)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    if a.step == "select":
        select(out)
    elif a.step == "fetch":
        fetch(out, a.threads)
    else:
        if not a.model:
            ap.error("--model face_landmarker.task is required for the irises step")
        irises(out, a.model)


if __name__ == "__main__":
    main()
