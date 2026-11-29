"""Metrics: confusion-matrix IoU / Dice, boundary F1 with pixel tolerance, iris / pupil centre error."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


class SegMeter:
    def __init__(self, classes, ignore=255, boundary_tol=2):
        self.classes = list(classes)
        self.C = len(classes)
        self.ignore = ignore
        self.tol = boundary_tol
        self.cm = np.zeros((self.C, self.C), np.int64)
        self.bf = [[] for _ in range(self.C)]
        self.err = {"iris_px": [], "pupil_px": [], "iris_rel": [], "pupil_rel": []}
        self.iris_ids = [self.classes.index(c) for c in ("iris", "pupil") if c in self.classes]
        self.pupil_id = self.classes.index("pupil") if "pupil" in self.classes else None

    def update(self, pred: np.ndarray, gt: np.ndarray):
        """pred, gt: (H, W) int arrays for one image."""
        v = gt != self.ignore
        self.cm += np.bincount(gt[v].astype(np.int64) * self.C + pred[v], minlength=self.C ** 2).reshape(self.C, self.C)
        for c in range(1, self.C):
            f = boundary_f1(pred == c, gt == c, v, self.tol)
            if f is not None:
                self.bf[c].append(f)
        # centre errors, normalised by the GT iris radius
        gi = np.isin(gt, self.iris_ids) & v
        if gi.sum() > 20:
            r = math.sqrt(gi.sum() / math.pi)
            pi = np.isin(pred, self.iris_ids) & v
            e = _centre_err(pi, gi)
            if e is not None:
                self.err["iris_px"].append(e)
                self.err["iris_rel"].append(e / r)
            if self.pupil_id is not None:
                gp = (gt == self.pupil_id) & v
                if gp.sum() > 5:
                    e = _centre_err((pred == self.pupil_id) & v, gp)
                    if e is not None:
                        self.err["pupil_px"].append(e)
                        self.err["pupil_rel"].append(e / r)

    def result(self) -> dict:
        cm = self.cm.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1)
        dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        out = {"mIoU": float(iou.mean()), "mIoU_fg": float(iou[1:].mean()), "mDice_fg": float(dice[1:].mean()),
               "pixel_acc": float(tp.sum() / max(cm.sum(), 1))}
        for i, c in enumerate(self.classes):
            out[f"IoU_{c}"] = float(iou[i])
            out[f"Dice_{c}"] = float(dice[i])
            if i > 0:
                out[f"BF_{c}"] = float(np.mean(self.bf[i])) if self.bf[i] else float("nan")
        bfs = [np.mean(b) for b in self.bf[1:] if b]
        out["mBF"] = float(np.mean(bfs)) if bfs else float("nan")
        for k, v in self.err.items():
            out[f"centre_err_{k}"] = float(np.median(v)) if v else float("nan")
        # failed detections count as missing centre
        return out


def _centre_err(pm, gm):
    if pm.sum() < 5:
        return None
    py, px = np.nonzero(pm)
    gy, gx = np.nonzero(gm)
    return float(math.hypot(px.mean() - gx.mean(), py.mean() - gy.mean()))


def _edges(m):
    m = m.astype(np.uint8)
    return (m - cv2.erode(m, np.ones((3, 3), np.uint8))) > 0


def boundary_f1(pm, gm, valid, tol):
    """Boundary F1 for one class (Csurka et al. 2013 style): boundary pixels within `tol` px count as
    matched. None when the class is absent in both prediction and ground truth."""
    pm, gm = pm & valid, gm & valid
    if not gm.any() and not pm.any():
        return None
    pe, ge = _edges(pm), _edges(gm)
    if not pe.any() or not ge.any():
        return 0.0
    dg = distance_transform_edt(~ge)
    dp = distance_transform_edt(~pe)
    prec = float((dg[pe] <= tol).mean())
    rec = float((dp[ge] <= tol).mean())
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
