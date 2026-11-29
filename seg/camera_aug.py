"""Camera effects as a segmentation augmentation, with the mask kept exactly aligned.

seg/camera.py renders what a phone could capture from a sharp photo: Renderer.render(base, circle, params)
does, in order: homography warp (roll, tilt) -> scene light -> corneal reflections -> auto-exposure
-> defocus + hand-shake blur + chromatic aberration -> lens smudge, vignette, veiling glare
-> Poisson-Gaussian sensor noise -> white balance, denoise smear, sharpening, tone curve -> JPEG.

How the mask stays aligned:
  * The only step that moves pixels is the homography H (everything else changes color or sharpness,
    not *where* a structure is). render() returns H, so the mask is warped with the SAME H using
    nearest-neighbour; pixels from outside the photo -> ignore.
  * We pass the iris circle measured from the mask and set r_frac = r / S and (cx, cy) = circle
    centre, so the warp has scale 1 and no shift: H is the identity, or a pure roll/tilt about the
    iris centre in `geometry: mild` mode. Distance and framing changes are left to the crop/zoom
    augmentation in seg/data/dataset.py.
  * The radius passed to the renderer is capped at 0.25*S so its "too close to focus" rule (which
    blurs everything when the iris is bigger than 27% of the frame) does not fire: here a big iris
    means a big crop, not a phone held too close.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from seg import camera as _camera


def iris_circle(mask: np.ndarray, iris_ids: list[int], S: int) -> tuple[float, float, float]:
    m = np.isin(mask, iris_ids)
    if m.sum() < 20:
        return S / 2, S / 2, 0.15 * S
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean()), float(math.sqrt(m.sum() / math.pi))


def _scale_to(p, k: float):
    """The simulator's blur sizes are in px of a 512 frame: scale them to this frame size."""
    p.defocus_cornea *= k
    p.defocus_lid *= k
    p.shake *= k
    if p.smudge is not None:
        p.smudge = dict(p.smudge, glow=p.smudge["glow"] * k, soft=p.smudge["soft"] * k,
                        streak_len=max(3.0, p.smudge["streak_len"] * k))


class CameraAug:
    def __init__(self, cfg: dict, classes: list[str], ignore_index: int = 255):
        self.cfg = cfg
        self.scfg = dict(cfg["aug"]["sim"])
        self.cam = _camera
        self.ignore = ignore_index
        self.iris_ids = [classes.index(c) for c in ("iris", "pupil") if c in classes]
        self._renderers = {}

    def renderer(self, S):
        if S not in self._renderers:
            self._renderers[S] = self.cam.Renderer({"size": S})
        return self._renderers[S]

    # ------------------------------------------------------------------ core
    def _render(self, img: np.ndarray, mask: np.ndarray, p, rng=None):
        S = img.shape[0]
        assert img.shape[0] == img.shape[1], "SimAug expects square crops"
        cx, cy, r = iris_circle(mask, self.iris_ids, S)
        r = min(r, 0.25 * S)
        p.r_frac, p.cx, p.cy = r / S, cx / S, cy / S
        out, aux = self.renderer(S).render(img, (cx, cy, r), p, want_aux=True)
        H = aux["H"]
        if np.abs(H - np.eye(3)).max() < 1e-6:
            m2 = mask
        else:  # same warp as the image, nearest neighbour; outside the photo -> ignore
            m2 = cv2.warpPerspective(mask, H, (S, S), flags=cv2.INTER_NEAREST,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=self.ignore)
        return out, m2

    # ------------------------------------------------------------------ training: random scene
    def random(self, img: np.ndarray, mask: np.ndarray, rng: np.random.Generator):
        s = self.scfg
        p, _bad = self.cam.sample_params(rng, s)
        if s.get("geometry", "mild") == "mild":
            t = float(s.get("max_tilt", 15))
            p.yaw, p.pitch = float(np.clip(p.yaw, -t, t)), float(np.clip(p.pitch, -t, t))
        else:
            p.roll = p.yaw = p.pitch = 0.0
        _scale_to(p, img.shape[0] / 512.0)
        return self._render(img, mask, p)

    # ------------------------------------------------------------------ evaluation: one factor
    def clean_params(self):
        p = self.cam.SceneParams()
        p.jpeg_q, p.ca, p.vignette, p.sharpen, p.contrast, p.isp_smear = 92, 0.0, 0.0, 0.0, 0.0, 0.0
        p.iso_base, p.wb_r, p.wb_b, p.veil, p.speculars = 1.0, 1.0, 1.0, 0.0, []
        return p

    def degrade(self, img: np.ndarray, mask: np.ndarray, kind: str, level: int, seed: int):
        """One degradation type at a fixed severity level (0 = clean), with fixed seeds.
        Blur sizes are given in px at 512 like the simulator, then scaled to this image size."""
        S = img.shape[0]
        k = S / 512.0
        rng = np.random.default_rng(seed)
        p = self.clean_params()
        p.noise_seed = int(rng.integers(1 << 30))
        p.shake_seed = int(rng.integers(1 << 30))
        L = int(level)
        if L > 0:
            if kind == "blur":       # defocus, disk PSF radius (px @512)
                p.defocus_cornea = p.defocus_lid = float([0, 2, 4, 7, 10, 14][min(L, 5)])
            elif kind == "shake":    # hand-shake random-walk PSF length (px @512)
                p.shake = [0, 6, 12, 20, 30, 45][min(L, 5)]
            elif kind == "dark":     # dim room beyond what auto-exposure can fix: dark + noisy + smeared
                p.ae_up_limit = 2.5
                p.illum_ev = -[0, 3.0, 3.8, 4.6, 5.4, 6.2][min(L, 5)]
                p.isp_smear = [0, 0.2, 0.35, 0.5, 0.7, 0.9][min(L, 5)]
            elif kind == "glare":    # corneal reflections + veiling glare
                n = [0, 1, 2, 2, 3, 3][min(L, 5)]
                for _ in range(n):
                    kd = str(rng.choice(["dot", "window", "tube", "ring"]))
                    rr, a = 0.6 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
                    p.speculars.append(self.cam.Specular(kd, rr * math.cos(a), rr * math.sin(a),
                                                         0.15 + 0.1 * L, float(rng.uniform(0, 180)), 6.0 * L))
                p.veil = [0, 0.05, 0.1, 0.18, 0.26, 0.35][min(L, 5)]
            elif kind == "haze":     # greasy lens: glow lifts blacks, kills contrast, softens detail
                p.smudge = {"k": [0, 0.2, 0.35, 0.5, 0.65, 0.8][min(L, 5)], "glow": 30.0,
                            "soft": 0.4 + 0.4 * L, "streak": 0.3, "streak_len": 40.0, "angle": float(rng.uniform(0, 180)),
                            "cover": 1.0, "cx": 0.5, "cy": 0.5, "seed": int(rng.integers(1 << 30))}
            else:
                raise KeyError(kind)
        _scale_to(p, k)
        return self._render(img, mask, p)
