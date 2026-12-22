"""Synthetic hair drawn as anti-aliased Bezier curves and alpha-blended onto a clean image.

Every random choice comes from the numpy Generator passed in, so a fixed seed gives
identical hairy images. Report the ranges below in Section 4.2.4.
"""
import numpy as np
import cv2

# (R, G, B) base colours, 0-255. Black, dark brown, brown, blond.
HAIR_COLOURS = {
    "black": (20, 15, 12),
    "dark_brown": (55, 35, 25),
    "brown": (95, 65, 40),
    "blond": (190, 160, 110),
}

DEFAULTS = dict(
    count=(5, 40),          # hairs per image
    length=(0.4, 1.3),      # chord length as a fraction of image side (may run off the edge)
    thickness=(1, 3),       # pixels at 256 x 256
    thickness_probs=(0.5, 0.35, 0.15),
    opacity=(0.7, 1.0),     # alpha
    curvature=(0.0, 0.15),  # control-point offset as a fraction of length
    colour_probs=(0.45, 0.30, 0.15, 0.10),
)


def _bezier(p0, p1, p2, p3, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def add_synthetic_hair(clean_rgb, rng, **kw):
    """Return (hairy uint8 RGB, hair mask uint8 {0,1}, params dict)."""
    p = {**DEFAULTS, **kw}
    h, w = clean_rgb.shape[:2]
    side = min(h, w)
    n = int(rng.integers(p["count"][0], p["count"][1] + 1))
    colour_name = rng.choice(list(HAIR_COLOURS), p=p["colour_probs"])  # one colour family per image
    base = np.array(HAIR_COLOURS[colour_name], np.float32)

    out = clean_rgb.astype(np.float32)
    mask = np.zeros((h, w), np.uint8)
    for _ in range(n):
        L = rng.uniform(*p["length"]) * side
        ang = rng.uniform(0, np.pi)
        c = rng.uniform([0, 0], [w, h])
        d = np.array([np.cos(ang), np.sin(ang)]) * L / 2
        p0, p3 = c - d, c + d
        normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
        k1, k2 = rng.uniform(-p["curvature"][1], p["curvature"][1], 2) * L
        p1 = p0 + (p3 - p0) / 3 + normal * k1
        p2 = p0 + 2 * (p3 - p0) / 3 + normal * k2
        pts = _bezier(p0, p1, p2, p3)
        pts_i = np.round(pts * 16).astype(np.int32).reshape(-1, 1, 2)  # 4-bit sub-pixel precision
        th = int(rng.choice(np.arange(p["thickness"][0], p["thickness"][1] + 1), p=p["thickness_probs"]))
        layer = np.zeros((h, w), np.uint8)
        cv2.polylines(layer, [pts_i], False, 255, thickness=th, lineType=cv2.LINE_AA, shift=4)
        alpha = (layer.astype(np.float32) / 255.0) * rng.uniform(*p["opacity"])
        colour = np.clip(base + rng.normal(0, 8, 3), 0, 255)  # small per-strand variation
        out = out * (1 - alpha[..., None]) + colour[None, None, :] * alpha[..., None]
        mask |= (layer > 64).astype(np.uint8)
    params = {"n_hairs": n, "colour": str(colour_name)}
    return np.clip(out, 0, 255).astype(np.uint8), mask, params
