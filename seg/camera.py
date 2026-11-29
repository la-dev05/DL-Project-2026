"""Phone-camera effects for eye photos, used as a training augmentation (and for the robustness test).

Given a sharp, well-lit eye photo and its iris circle, render what a phone could capture instead.
Everything happens in linear light, in the order a real camera works:

  scene      small roll / tilt about the iris centre (homography; the mask gets the same warp)
             illumination (level, side-light gradient, soft shadow) -> multiplicative light map
             corneal reflections (dot, window, ring light, tube light) -> additive highlights
  exposure   auto-exposure compensates the light level within its range; what it can't fix stays
             as exposure error; the extra gain becomes noise and the longer shutter more shake blur
  optics     defocus (disk-shaped blur, separate radius for the cornea and the lids), hand-shake
             blur (random-walk path), chromatic aberration, lens smudge, vignetting, veiling glare
  sensor     saturation, Poisson-Gaussian noise scaled by gain
  processing white-balance error, denoising that smears detail, sharpening, tone curve, JPEG

Only numpy + OpenCV. seg/camera_aug.py wraps this for segmentation (keeps the mask aligned).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

_SRGB2LIN = None

def srgb_to_linear(img_u8: np.ndarray) -> np.ndarray:
    global _SRGB2LIN
    if _SRGB2LIN is None:
        x = np.arange(256) / 255.0
        _SRGB2LIN = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return _SRGB2LIN[img_u8]


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# ----------------------------------------------------------------------------- parameters
@dataclass
class Specular:
    kind: str            # dot | window | ring | tube
    u: float             # position relative to iris centre, in iris radii
    v: float
    size: float          # in iris radii
    angle: float
    intensity: float     # linear, relative to diffuse white (>1 saturates)


@dataclass
class SceneParams:
    # geometry
    r_frac: float = 0.15          # iris radius / frame size
    cx: float = 0.5               # iris centre in frame (0..1)
    cy: float = 0.5
    roll: float = 0.0             # deg
    yaw: float = 0.0              # deg
    pitch: float = 0.0
    # light
    illum_ev: float = 0.0         # scene light level relative to ideal
    grad_ev: float = 0.0          # side-light falloff across the frame (EV)
    grad_dir: float = 0.0
    shadow: float = 0.0           # depth of a soft shadow blob (0..1)
    shadow_xy: tuple = (0.5, 0.5)
    spot_bias: float = 0.0        # metering error from a bright spot on the face (EV, >0 = overexposed)
    ae_up_limit: float = 2.5      # how many EV the phone can brighten (ISO + shutter)
    ae_err: float = 0.0
    wb_r: float = 1.0             # white-balance error gains
    wb_b: float = 1.0
    # glare
    speculars: list = field(default_factory=list)
    veil: float = 0.0
    # optics
    defocus_cornea: float = 0.0   # disk radius px @512
    defocus_lid: float = 0.0
    shake: float = 0.0            # hand-shake blur length px @512 at nominal shutter
    shake_seed: int = 0
    ca: float = 0.0               # chromatic aberration px
    vignette: float = 0.0
    # sensor / ISP
    iso_base: float = 1.0
    sharpen: float = 0.0
    contrast: float = 0.0
    jpeg_q: int = 90
    noise_seed: int = 0
    mode: str = "sharp"           # focus mode tag, for analysis only
    smudge: dict | None = None    # grease / fingerprint film on the camera lens (see sample_smudge)
    isp_smear: float = 0.0        # edge-preserving noise reduction strength (removes texture, keeps edges)


def sample_params(rng: np.random.Generator, cfg: dict) -> tuple[SceneParams, set]:
    """Sample a random scene. Returns params and the set of factor groups that were made bad.

    Each group is made bad with probability p_factor_bad (or none, with probability p_all_good).
    The "spectacles" group is never rendered here, but its random draws are kept so that the
    random sequence, and so every training run, is the same as in the reported experiments."""
    s = cfg
    lo, hi = s["ideal_r"]
    all_good = rng.random() < s["p_all_good"]
    groups = ["distance", "center", "angle", "exposure", "glare", "focus", "motion", "spectacles", "lens"]
    bad = set() if all_good else {g for g in groups if rng.random() < s["p_factor_bad"]}
    if not all_good and not bad:
        bad = {groups[rng.integers(len(groups))]}
    p = SceneParams()

    # distance
    if "distance" in bad:
        p.r_frac = rng.uniform(0.035, lo * 0.95) if rng.random() < 0.55 else rng.uniform(hi * 1.05, 0.42)
    else:
        p.r_frac = rng.uniform(lo, hi)
    # framing
    if "center" in bad:
        ang = rng.uniform(0, 2 * math.pi)
        mag = rng.uniform(s["ideal_offset"] * 1.1, 0.48)
        p.cx, p.cy = 0.5 + mag * math.cos(ang), 0.5 + mag * math.sin(ang)
    else:
        mag = s["ideal_offset"] * math.sqrt(rng.random())
        ang = rng.uniform(0, 2 * math.pi)
        p.cx, p.cy = 0.5 + mag * math.cos(ang), 0.5 + mag * math.sin(ang)
    p.roll = rng.normal(0, 10)
    # angle
    if "angle" in bad:
        t = rng.uniform(s["ideal_angle"] * 1.1, 42)
        a = rng.uniform(0, 2 * math.pi)
        p.yaw, p.pitch = t * math.cos(a), t * math.sin(a)
    else:
        t = s["ideal_angle"] * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        p.yaw, p.pitch = t * math.cos(a), t * math.sin(a)
    # light
    p.ae_up_limit = rng.uniform(1.5, 3.5)
    p.ae_err = rng.normal(0, 0.25)
    p.iso_base = rng.uniform(0.8, 2.0)
    if "exposure" in bad:
        kind = rng.random()
        if kind < 0.55:        # dim room beyond what AE can fix
            p.illum_ev = -(p.ae_up_limit + rng.uniform(0.8, 4.0))
        elif kind < 0.75:      # strong uneven side light, eye in shadow
            p.grad_ev = rng.uniform(1.8, 3.5)
            p.shadow = rng.uniform(0.5, 0.85)
            p.illum_ev = rng.uniform(-1.5, 0)
        else:                  # spot-lit face, AE meters the dark background -> eye blown out
            p.spot_bias = rng.uniform(1.0, 2.6)
    else:
        p.illum_ev = rng.uniform(-p.ae_up_limit + 0.2, 1.5)
        p.grad_ev = rng.uniform(0, 0.8)
        p.shadow = rng.uniform(0, 0.2) if rng.random() < 0.3 else 0.0
    p.grad_dir = rng.uniform(0, 2 * math.pi)
    p.shadow_xy = (rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8))
    warm = rng.normal(0, 0.12)
    p.wb_r, p.wb_b = float(np.exp(warm)), float(np.exp(-warm + rng.normal(0, 0.04)))
    # glare
    p.speculars = []
    if "glare" in bad:
        for _ in range(rng.integers(1, 4)):
            kind = rng.choice(["dot", "window", "ring", "tube"], p=[0.35, 0.3, 0.15, 0.2])
            size = {"dot": rng.uniform(0.12, 0.35), "window": rng.uniform(0.25, 0.65),
                    "ring": rng.uniform(0.3, 0.7), "tube": rng.uniform(0.3, 0.8)}[kind]
            rr = 0.75 * math.sqrt(rng.random())
            a = rng.uniform(0, 2 * math.pi)
            p.speculars.append(Specular(kind, rr * math.cos(a), rr * math.sin(a), size,
                                        rng.uniform(0, 180), rng.uniform(4, 40)))
        p.veil = rng.uniform(0.12, 0.35) if rng.random() < 0.35 else 0.0
    else:
        if rng.random() < 0.4:  # small harmless catch-light
            a = rng.uniform(0, 2 * math.pi)
            p.speculars.append(Specular("dot", 0.4 * math.cos(a), 0.4 * math.sin(a),
                                        rng.uniform(0.03, 0.07), 0, rng.uniform(2, 8)))
        p.veil = rng.uniform(0, 0.05)
    # focus
    if "focus" in bad:
        m = rng.random()
        if m < 0.5:
            p.mode = "lash_focus"   # the failure ordinary blur scores miss
            p.defocus_cornea = rng.uniform(2.0, 9.0)
            p.defocus_lid = rng.uniform(0, 0.8)
        elif m < 0.8:
            p.mode = "global_defocus"
            p.defocus_cornea = rng.uniform(2.0, 11.0)
            p.defocus_lid = p.defocus_cornea * rng.uniform(0.7, 1.3)
        else:
            p.mode = "background_focus"
            p.defocus_cornea = rng.uniform(2.5, 12.0)
            p.defocus_lid = p.defocus_cornea * rng.uniform(0.85, 1.1)
    else:
        p.mode = "sharp"
        p.defocus_cornea = rng.uniform(0, 0.8)
        p.defocus_lid = rng.uniform(0, 1.6) if rng.random() < 0.5 else rng.uniform(0, 0.8)
    # motion
    if "motion" in bad:  # hand shake, sometimes a fast sweep (long, nearly straight streak)
        p.shake = rng.uniform(4, 26) if rng.random() < 0.7 else rng.uniform(26, 48)
    else:
        p.shake = rng.uniform(0, 1.6) if rng.random() < 0.7 else 0.0
    if "spectacles" in bad:
        _skip_spectacle_draws(rng)
    p.smudge = sample_smudge(rng) if "lens" in bad else (sample_smudge(rng, light=True) if rng.random() < 0.15 else None)
    # phone/webcam noise reduction that wipes fine texture: mostly mild, sometimes heavy
    p.isp_smear = float(rng.uniform(0.0, 0.25) if rng.random() < 0.7 else rng.uniform(0.25, 1.0))
    p.shake_seed = int(rng.integers(1 << 30))
    # misc optics / ISP
    p.ca = rng.uniform(0, 1.2)
    p.vignette = rng.uniform(0, 0.45)
    p.sharpen = rng.uniform(0, 0.8)
    p.contrast = rng.uniform(-0.1, 0.25)
    p.jpeg_q = int(rng.integers(45, 96))
    p.noise_seed = int(rng.integers(1 << 30))
    return p, bad


def _skip_spectacle_draws(rng: np.random.Generator) -> None:
    """Consume the random draws of the (unused) spectacles option, in the original order."""
    style = rng.choice(["thick", "thin", "metal"], p=[0.45, 0.3, 0.25])
    if style == "metal":
        _color = rng.choice([[0.55, 0.42, 0.2], [0.5, 0.5, 0.52], [0.1, 0.1, 0.11]])
        _thick = rng.uniform(0.15, 0.25)
    else:
        _color = rng.choice([[0.012, 0.011, 0.01], [0.05, 0.03, 0.018], [0.09, 0.05, 0.02], [0.02, 0.025, 0.05]])
        _thick = rng.uniform(0.6, 1.3) if style == "thick" else rng.uniform(0.33, 0.5)
    refl = []
    for _ in range(int(rng.integers(0, 4))):  # broad reflections on the lens surface
        refl.append({"u": rng.uniform(-3.0, 3.0), "v": rng.uniform(-2.0, 2.0), "size": rng.uniform(0.8, 3.5),
                     "angle": rng.uniform(0, 180), "intensity": rng.uniform(0.15, 1.2),
                     "kind": str(rng.choice(["window", "tube", "dot"])),
                     "tint": [1.0, 1.0, 1.0] if rng.random() < 0.6 else
                     [float(x) for x in rng.choice([[0.6, 1.0, 0.7], [0.9, 0.6, 1.0], [0.6, 0.8, 1.0]])]})
    rng.normal(0, 0.8), rng.uniform(0.2, 1.4), rng.uniform(7.5, 9.5), rng.uniform(5.0, 7.0)
    rng.normal(0, 6), rng.uniform(2.4, 4.5), rng.normal(0, 0.05), rng.uniform(0, 0.08)
    [rng.normal(0, 0.04) for _ in range(3)]
    rng.choice([-1, 1])


def sample_smudge(rng: np.random.Generator, light: bool = False) -> dict:
    """A greasy/fingerprint film on the lens: part of the light is scattered into a wide glow
    (lifts blacks, kills contrast), ridges streak bright highlights along one direction, and the
    film itself slightly softens detail. Coverage can be partial (a thumb print on one side)."""
    k = rng.uniform(0.04, 0.12) if light else rng.uniform(0.15, 0.55)
    return {"k": float(k), "glow": float(rng.uniform(8, 45)), "soft": float(rng.uniform(0.3, 0.9) if light else rng.uniform(0.8, 2.4)),
            "streak": float(rng.uniform(0, 0.6)), "streak_len": float(rng.uniform(15, 70)),
            "angle": float(rng.uniform(0, 180)), "cover": float(rng.uniform(0.5, 1.0)),
            "cx": float(rng.uniform(0.2, 0.8)), "cy": float(rng.uniform(0.2, 0.8)), "seed": int(rng.integers(1 << 30))}


# ----------------------------------------------------------------------------- kernels
_DISK_CACHE: dict = {}


def disk_kernel(radius: float) -> np.ndarray:
    key = round(radius, 2)
    if key in _DISK_CACHE:
        return _DISK_CACHE[key]
    R = int(math.ceil(radius)) + 1
    ss = 4  # supersampled, anti-aliased disk with a slightly bright rim (bokeh)
    y, x = np.mgrid[-R:R + 1:1 / ss, -R:R + 1:1 / ss]
    d = np.hypot(x, y)
    k = ((d <= radius) * (1.0 + 0.25 * (d / max(radius, 1e-3)) ** 4)).astype(np.float32)
    k = cv2.resize(k, (2 * R + 1, 2 * R + 1), interpolation=cv2.INTER_AREA)
    k /= k.sum()
    _DISK_CACHE[key] = k
    return k


def shake_kernel(length: float, seed: int) -> np.ndarray:
    """Random-walk camera-shake trajectory (in the spirit of Boracchi & Foi 2012)."""
    if length < 0.5:
        return np.ones((1, 1), np.float32)
    rng = np.random.default_rng(seed)
    n = max(8, int(length * 4))
    v = rng.normal(size=2)
    v /= np.linalg.norm(v)
    pts = [np.zeros(2)]
    for _ in range(n):
        v = v + rng.normal(scale=0.35, size=2) - 0.05 * pts[-1] / max(length, 1)
        v /= np.linalg.norm(v)
        pts.append(pts[-1] + v)
    pts = np.array(pts)
    pts -= pts.mean(0)
    pts *= length / max(np.ptp(pts, 0).max(), 1e-3)
    R = int(math.ceil(np.abs(pts).max())) + 2
    k = np.zeros((2 * R + 1, 2 * R + 1), np.float32)
    for x, y in pts:  # bilinear splat
        x0, y0 = int(math.floor(x)) + R, int(math.floor(y)) + R
        fx, fy = x - math.floor(x), y - math.floor(y)
        k[y0, x0] += (1 - fx) * (1 - fy)
        k[y0, x0 + 1] += fx * (1 - fy)
        k[y0 + 1, x0] += (1 - fx) * fy
        k[y0 + 1, x0 + 1] += fx * fy
    return k / k.sum()


def disk_to_sigma(radius: float) -> float:
    return radius / 2.0  # std of a uniform disk of radius R is R/2


# ----------------------------------------------------------------------------- render
BLUR_LEVELS = np.array([0, 0.75, 1.5, 2.5, 4, 6, 9, 13, 18], np.float32)


class Renderer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.S = cfg["size"]

    # geometry -------------------------------------------------------------
    def homography(self, circle, p: SceneParams, pre_scale: float) -> np.ndarray:
        """Maps (pre-scaled) base pixel coords -> frame pixel coords."""
        S = self.S
        cx, cy, r = [v * pre_scale for v in circle]
        s = p.r_frac * S / r
        T0 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float64)
        Sc = np.diag([s, s, 1.0])
        th = math.radians(p.roll)
        Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
        # tilt the (planar) eye: rotate about the iris centre, project with focal f
        f = 1.4 * S
        ya, pi_ = math.radians(p.yaw), math.radians(p.pitch)
        Ry = np.array([[math.cos(ya), 0, math.sin(ya)], [0, 1, 0], [-math.sin(ya), 0, math.cos(ya)]])
        Rx = np.array([[1, 0, 0], [0, math.cos(pi_), -math.sin(pi_)], [0, math.sin(pi_), math.cos(pi_)]])
        Rt = Ry @ Rx
        # plane z=0 at depth f: x' = f * (Rt @ [x,y,0] + [0,0,f]) / z
        P = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1]]) @ np.column_stack([Rt[:, 0], Rt[:, 1], Rt[:, 2] * 0 + np.array([0, 0, f])])
        T1 = np.array([[1, 0, p.cx * S], [0, 1, p.cy * S], [0, 0, 1]])
        H = T1 @ P @ Rz @ Sc @ T0
        return H / H[2, 2]

    @staticmethod
    def project_circle(H, cx, cy, r, n=48):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pts = np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1).astype(np.float64)
        q = cv2.perspectiveTransform(pts[None], H)[0]
        c = cv2.perspectiveTransform(np.array([[[cx, cy]]], np.float64), H)[0, 0]
        x, y = q[:, 0], q[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        return c, math.sqrt(area / math.pi), q

    def prepare_base(self, base_u8: np.ndarray, circle, r_frac: float):
        """Pre-downscale the base (anti-aliased) so the warp is ~1:1. Returns linear float."""
        r_target = r_frac * self.S
        scale = min(1.0, 1.15 * r_target / circle[2])
        if scale < 0.999:
            base_u8 = cv2.resize(base_u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return srgb_to_linear(base_u8), scale

    # main -------------------------------------------------------------------
    def render(self, base_u8: np.ndarray, circle, p: SceneParams, want_aux=True):
        S = self.S
        lin, pre = self.prepare_base(base_u8, circle, p.r_frac)
        H = self.homography(circle, p, pre)

        img = cv2.warpPerspective(lin, H, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        valid = cv2.warpPerspective(np.ones(lin.shape[:2], np.float32), H, (S, S), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if valid.min() < 0.999:  # small slivers outside the photo: wide soft blend of its edge colours
            fill = cv2.GaussianBlur(img, (0, 0), S / 10)
            v = cv2.GaussianBlur(valid, (0, 0), S / 60)[..., None]
            img = img * v + fill * (1 - v)

        c_f, r_f, poly = self.project_circle(H, *(v * pre for v in circle))
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
        dist = np.hypot(xx - c_f[0], yy - c_f[1]) / max(r_f, 1e-3)

        # --- illumination (scene) ------------------------------------------------
        gx = (xx / S - 0.5) * math.cos(p.grad_dir) + (yy / S - 0.5) * math.sin(p.grad_dir)
        light = np.power(2.0, p.grad_ev * gx).astype(np.float32)
        if p.shadow > 0:
            sx, sy = p.shadow_xy
            light *= 1 - p.shadow * np.exp(-(((xx / S - sx) ** 2 + (yy / S - sy) ** 2) / 0.06))
        img = img * light[..., None]

        # corneal reflections (scene radiance, white-ish light source)
        spec = np.zeros((S, S), np.float32)
        for sp in p.speculars:
            spec += self._specular(sp, c_f, r_f, S)
        if spec.max() > 0:
            img = img + spec[..., None] * np.array([1.0, 0.98, 0.95], np.float32)

        # --- auto exposure ------------------------------------------------------
        comp = float(np.clip(-p.illum_ev, -3.0, p.ae_up_limit))
        exposure = 2.0 ** (p.illum_ev + comp + p.ae_err + p.spot_bias)
        gain = p.iso_base * 2.0 ** max(0.0, comp - 0.5)
        shutter = 2.0 ** max(0.0, comp - 1.5)  # once ISO runs out, the shutter gets longer
        img = img * exposure

        # --- optics ------------------------------------------------------------
        close_limit = max(0.0, p.r_frac - 0.27) * 55.0  # too close for the lens to focus
        rc = math.hypot(p.defocus_cornea, close_limit)
        rl = math.hypot(p.defocus_lid, close_limit)
        w_c = np.clip((1.35 - dist) / 0.45, 0, 1)
        rmap = (w_c * rc + (1 - w_c) * rl).astype(np.float32)
        img = self._varying_blur(img, rmap)
        shake_len = p.shake * shutter
        if shake_len >= 0.5:
            img = cv2.filter2D(img, -1, shake_kernel(shake_len, p.shake_seed), borderType=cv2.BORDER_REFLECT)
        if p.ca > 0.05:  # lateral CA: scale red/blue planes slightly about the centre
            for ch, k in ((0, 1 + p.ca / S), (2, 1 - p.ca / S)):
                M = np.array([[k, 0, (1 - k) * S / 2], [0, k, (1 - k) * S / 2]], np.float32)
                img[..., ch] = cv2.warpAffine(img[..., ch], M, (S, S), borderMode=cv2.BORDER_REFLECT)
        smudge_soft = 0.0
        if p.smudge is not None:
            img, smudge_soft = self._smudge(img, p.smudge, S, xx, yy)
        rn2 = ((xx / S - 0.5) ** 2 + (yy / S - 0.5) ** 2) / 0.5
        img = img * (1 - p.vignette * rn2)[..., None]
        if p.veil > 0:
            haze = cv2.GaussianBlur(img.mean(2), (0, 0), S / 6)
            img = img * (1 - 0.5 * p.veil) + p.veil * (0.25 + haze[..., None])

        # --- sensor --------------------------------------------------------------
        img = np.clip(img, 0, 1)
        rng = np.random.default_rng(p.noise_seed)
        a = 6e-5 * gain          # shot-noise coefficient
        b = (1.2e-3 * gain) ** 2  # read noise variance
        noise_std = math.sqrt(a * 0.18 + b)
        img = img + rng.standard_normal(img.shape, dtype=np.float32) * np.sqrt(a * img + b)
        img = np.clip(img, 0, 1)

        # --- ISP ---------------------------------------------------------------
        img = img * np.array([p.wb_r, 1.0, p.wb_b], np.float32)
        dn_sigma = float(np.clip((noise_std - 0.004) * 90, 0, 2.2))
        if dn_sigma > 0.15:
            img = cv2.GaussianBlur(img, (0, 0), dn_sigma)
        out = linear_to_srgb(img)
        if p.isp_smear > 0.02:
            # edge-preserving noise reduction (bilateral): flattens iris texture, keeps edges crisp.
            # Stronger when the sensor gain (dim light) is high, like real phone/webcam pipelines.
            amt = float(np.clip(p.isp_smear * (1 + 0.5 * max(0.0, math.log2(gain))), 0, 1.5))
            sm = cv2.bilateralFilter(out.astype(np.float32), d=0, sigmaColor=0.04 + 0.08 * amt, sigmaSpace=1.0 + 2.0 * amt)
            out = np.clip(out * (1 - min(1.0, amt)) + sm * min(1.0, amt), 0, 1)
        else:
            amt = 0.0
        if p.contrast:
            out = np.clip(out + p.contrast * (out - 0.5) * (1 - np.abs(2 * out - 1)), 0, 1)
        if p.sharpen > 0:
            out = np.clip(out + p.sharpen * (out - cv2.GaussianBlur(out, (0, 0), 1.0)), 0, 1)
        out_u8 = (out * 255 + 0.5).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", out_u8[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, p.jpeg_q])
        out_u8 = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy()

        if not want_aux:
            return out_u8, None
        return out_u8, {"H": H, "pre": pre}

    def _smudge(self, img, sm, S, xx, yy):
        """Lens contamination. Returns (image, softness sigma it adds at the eye)."""
        rng = np.random.default_rng(sm["seed"])
        # coverage mask: blotchy film, centred somewhere on the lens
        blot = cv2.resize(rng.random((5, 5)).astype(np.float32), (S, S), interpolation=cv2.INTER_CUBIC)
        dist = np.hypot(xx / S - sm["cx"], yy / S - sm["cy"])
        m = np.clip((sm["cover"] * 1.2 - dist) / 0.25, 0, 1) * np.clip(0.6 + 0.6 * blot, 0, 1)
        m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), S / 20)[..., None]
        k = sm["k"]
        soft = cv2.GaussianBlur(img, (0, 0), sm["soft"])
        glow = cv2.GaussianBlur(img, (0, 0), sm["glow"])
        out = img * (1 - m) + m * ((1 - k) * soft + k * glow)
        if sm["streak"] > 0.05:  # ridges smear bright highlights into streaks
            hi = np.clip(img - 0.7, 0, None)
            L = int(sm["streak_len"]) | 1
            ker = np.zeros((L, L), np.float32)
            ker[L // 2, :] = 1.0
            M = cv2.getRotationMatrix2D((L / 2, L / 2), sm["angle"], 1.0)
            ker = cv2.warpAffine(ker, M, (L, L))
            ker /= max(ker.sum(), 1e-6)
            out = out + m * sm["streak"] * cv2.filter2D(hi, -1, ker) * 3.0
        return out, float(sm["soft"] * float(m.mean()) / max(float(m.max()), 1e-3) if m.max() > 0 else 0.0)

    def _varying_blur(self, img: np.ndarray, rmap: np.ndarray) -> np.ndarray:
        rmax = float(rmap.max())
        if rmax < 0.3:
            return img
        levels = BLUR_LEVELS[: int(np.searchsorted(BLUR_LEVELS, rmax)) + 1]
        if levels[-1] < rmax:
            levels = np.append(levels, rmax)
        stack = [img if L == 0 else cv2.filter2D(img, -1, disk_kernel(float(L)), borderType=cv2.BORDER_REFLECT)
                 for L in levels]
        idx = np.clip(np.searchsorted(levels, rmap) - 1, 0, len(levels) - 2)
        lo, hi = levels[idx], levels[idx + 1]
        t = np.clip((rmap - lo) / np.maximum(hi - lo, 1e-6), 0, 1)[..., None]
        out = np.zeros_like(img)
        for i in range(len(levels) - 1):
            m = (idx == i)[..., None]
            if m.any():
                out += m * ((1 - t) * stack[i] + t * stack[i + 1])
        return out

    @staticmethod
    def _specular(sp: Specular, c_f, r_f, S) -> np.ndarray:
        cx, cy = c_f[0] + sp.u * r_f, c_f[1] + sp.v * r_f
        size = max(1.5, sp.size * r_f)
        m = np.zeros((S, S), np.float32)
        ctr = (int(round(cx * 4)), int(round(cy * 4)))
        hi = np.zeros((S, S), np.float32)
        if sp.kind == "dot":
            cv2.ellipse(hi, ctr, (int(size * 4 * 0.5), int(size * 4 * 0.45)), sp.angle, 0, 360, 1.0, -1,
                        cv2.LINE_AA, shift=2)
        elif sp.kind == "window":
            w, h = size, size * 0.75
            box = cv2.boxPoints(((cx, cy), (w, h), sp.angle))
            cv2.fillPoly(hi, [np.round(box * 4).astype(np.int32)], 1.0, cv2.LINE_AA, shift=2)
            for a in (0, 90):  # window frame cross
                bar = cv2.boxPoints(((cx, cy), (w * (1 if a == 0 else 0.08), h * (0.08 if a == 0 else 1)),
                                     sp.angle))
                cv2.fillPoly(hi, [np.round(bar * 4).astype(np.int32)], 0.0, cv2.LINE_AA, shift=2)
        elif sp.kind == "ring":
            cv2.ellipse(hi, ctr, (int(size * 4 * 0.5), int(size * 4 * 0.5)), 0, 0, 360, 1.0,
                        max(1, int(size * 0.12)), cv2.LINE_AA, shift=2)
        else:  # tube light
            box = cv2.boxPoints(((cx, cy), (size, max(1.5, size * 0.12)), sp.angle))
            cv2.fillPoly(hi, [np.round(box * 4).astype(np.int32)], 1.0, cv2.LINE_AA, shift=2)
        m = cv2.GaussianBlur(hi, (0, 0), 0.8) * sp.intensity
        bloom = cv2.GaussianBlur(hi, (0, 0), max(2.0, size * 0.6)) * sp.intensity * 0.12
        return m + bloom
