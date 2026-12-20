#!/usr/bin/env python3
"""Procedurally generate the AETHERIUM agent avatar.

Both primitives come straight out of lab 0x05 (Stanford CS149 asst1):

  * Mandelbrot escape-time iteration (prog1) supplies the structure — the
    boundary detail of the fractal becomes the nebula.
  * K-Means centroid quantisation (prog6) collapses a continuous gradient into a
    fixed palette of centroids, which is what makes the result read as a crisp
    emblem instead of a smeared gradient.

The palette is the Glass Sea used across the site: void, deep blue, cyan,
violet, near-white.

Deterministic: same seed, same bytes. Run from the repository root:

    python src/generate_avatar.py            # -> agent_avatar.png
    python src/generate_avatar.py --size 512
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SEED = 7

# Glass Sea palette: (position 0..1, r, g, b)
STOPS = [
    (0.00, 0x04, 0x06, 0x0E),
    (0.18, 0x07, 0x0B, 0x1A),
    (0.38, 0x0F, 0x2A, 0x4A),
    (0.56, 0x12, 0x50, 0x7F),
    (0.72, 0x22, 0xD3, 0xEE),
    (0.86, 0x6E, 0xE7, 0xFF),
    (0.95, 0xA7, 0x8B, 0xFA),
    (1.00, 0xF0, 0xFD, 0xFF),
]


def mandelbrot(w: int, h: int, maxit: int = 220) -> np.ndarray:
    """Smooth escape-time field, exactly the maths of prog1_mandelbrot_threads."""
    # Seahorse valley / period-2 bulb: dense filament detail instead of the
    # large flat interior of the full-set view, which reads as a black blob at
    # avatar sizes.
    xs = np.linspace(-1.48, -0.34, w, dtype=np.float32)
    ys = np.linspace(-0.57, 0.57, h, dtype=np.float32)
    c = xs[None, :] + 1j * ys[:, None]
    z = np.zeros_like(c, dtype=np.complex64)
    out = np.full(c.shape, 0.0, dtype=np.float32)
    alive = np.ones(c.shape, dtype=bool)

    for i in range(maxit):
        z[alive] = z[alive] * z[alive] + c[alive]
        mag = np.abs(z)
        esc = alive & (mag > 2.0)
        if esc.any():
            # smooth colouring: i + 1 - log2(|z|). |z| can overflow to inf on the
            # boundary, so keep it finite before the log or the cast yields NaN.
            m = np.where(np.isfinite(mag[esc]), mag[esc], 2.0)
            out[esc] = (i + 1 - np.log2(np.maximum(m, 2.0))).astype(np.float32)
        alive &= ~esc
        if not alive.any():
            break

    # normalise by the iteration budget, not by the observed max: an inf or NaN
    # anywhere in the field would otherwise zero the whole image.
    out = np.nan_to_num(out, nan=0.0, posinf=float(maxit), neginf=0.0)
    out = np.clip(out, 0.0, float(maxit))

    # Most of this view escapes within a handful of iterations, so dividing by the
    # iteration budget leaves everything in the darkest fifth of the palette.
    # Stretch the non-interior pixels across the full ramp instead; the set
    # itself (out == 0) stays void.
    nz = out[out > 0]
    if nz.size:
        lo, hi = np.percentile(nz, 4), np.percentile(nz, 96)
        if hi <= lo:
            hi = lo + 1e-6
        out = np.clip((out - lo) / (hi - lo), 0.0, 1.0)
        out[out <= 0] = 0.0
    return out


def gradient_lut(n: int = 1024) -> np.ndarray:
    """Continuous Glass Sea gradient as an (n, 3) uint8 lookup table."""
    pos = np.linspace(0, 1, n)
    lut = np.zeros((n, 3), dtype=np.float32)
    for ch in range(3):
        lut[:, ch] = np.interp(pos, [s[0] for s in STOPS], [s[ch + 1] for s in STOPS])
    return lut.astype(np.uint8)


def colourise(field: np.ndarray, lut: np.ndarray) -> np.ndarray:
    idx = np.clip((np.power(np.clip(field, 0.0, 1.0), 0.85) * (len(lut) - 1)).astype(np.int32), 0, len(lut) - 1)
    return lut[idx]


def compose_sea(art: np.ndarray) -> np.ndarray:
    """Mirror the sky into a rippled glass sea across the lower half."""
    h, w = art.shape[:2]
    horizon = int(h * 0.54)
    canvas = art.copy()

    mirror = np.clip(2 * horizon - np.arange(horizon, h), 0, horizon - 1)
    sea = art[mirror].astype(np.float32)

    # deterministic ripple: horizontal shear plus vertical bob
    for row in range(sea.shape[0]):
        shift = int(round(6.0 * np.sin(row * 0.085) * np.cos(row * 0.021)))
        if shift:
            sea[row] = np.roll(sea[row], shift, axis=0)
        sea[row] *= 0.78                       # water is darker than sky

    # denser blue near the horizon, deeper void at the bottom
    depth = np.linspace(0, 1, sea.shape[0])[:, None, None]
    sea = sea * (1.0 - 0.35 * depth) + np.array([6, 12, 26], dtype=np.float32) * 0.35 * depth

    canvas[horizon:] = np.clip(sea, 0, 255).astype(np.uint8)

    # horizon glow
    for d in range(-6, 7):
        y = horizon + d
        if 0 <= y < h:
            k = 1.0 - abs(d) / 7.0
            canvas[y] = np.clip(canvas[y].astype(np.float32) + np.array([30, 90, 120]) * k * 0.5, 0, 255).astype(np.uint8)
    return canvas


def draw_emblem(quantised: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Overlay the Space Valkyrie shard on top of the quantised background.

    Drawn *after* quantisation on purpose: an alpha-blended emblem painted first
    gets snapped to a background centroid and disappears. The colours here are
    taken from the K-Means centroids, so the emblem still belongs to the palette
    the fractal produced.
    """
    h, w = quantised.shape[:2]
    img = Image.fromarray(quantised).convert("RGBA")

    lum = centroids @ np.array([0.2126, 0.7152, 0.0722])
    bright = tuple(int(v) for v in centroids[int(np.argmax(lum))])
    accent = tuple(int(v) for v in centroids[int(np.argmax(centroids[:, 2] - centroids[:, 0]))])
    dark = tuple(int(v) for v in centroids[int(np.argmin(lum))])

    cx, cy = w // 2, int(h * 0.38)
    r = int(w * 0.20)

    # soft darkening behind the emblem so it separates from the fractal
    halo = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    hd = ImageDraw.Draw(halo)
    hd.ellipse([cx - int(r * 1.9), cy - int(r * 1.9), cx + int(r * 1.9), cy + int(r * 1.9)],
               fill=dark + (170,))
    halo = halo.filter(ImageFilter.GaussianBlur(radius=w * 0.055))
    img = Image.alpha_composite(img, halo)

    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # orbit rings with a slow tilt, bright enough to survive any downscale
    for rr, alpha in ((int(r * 1.55), 150), (int(r * 1.28), 110), (int(r * 1.02), 190)):
        d.ellipse([cx - rr, cy - int(rr * 0.34), cx + rr, cy + int(rr * 0.34)],
                  outline=accent + (alpha,), width=max(2, w // 400))

    hull = [(cx, cy - int(r * 1.05)), (cx + int(r * 0.48), cy),
            (cx, cy + int(r * 1.05)), (cx - int(r * 0.48), cy)]
    d.polygon(hull, fill=accent + (235,), outline=bright + (255,))
    d.line([(cx, cy - int(r * 1.05)), (cx, cy + int(r * 1.05))],
           fill=bright + (210,), width=max(2, w // 420))
    d.ellipse([cx - int(r * 0.10), cy - int(r * 0.10),
               cx + int(r * 0.10), cy + int(r * 0.10)], fill=bright + (255,))

    glow = layer.filter(ImageFilter.GaussianBlur(radius=w * 0.010))
    out = Image.alpha_composite(Image.alpha_composite(img, glow), layer).convert("RGB")
    return np.array(out)


def kmeans_palette(img: np.ndarray, k: int = 8, iters: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Lab 0x05's K-Means, applied to colour instead of data points."""
    h, w = img.shape[:2]
    px = img.reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(SEED)

    sample = px[rng.choice(len(px), min(60000, len(px)), replace=False)]
    cent = sample[rng.choice(len(sample), k, replace=False)].copy()

    for _ in range(iters):
        d = ((sample[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                cent[j] = sample[m].mean(0)

    # assign every pixel in chunks to keep memory flat
    out = np.empty_like(px)
    step = 250_000
    for s in range(0, len(px), step):
        chunk = px[s:s + step]
        d = ((chunk[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
        out[s:s + step] = cent[d.argmin(1)]
    return out.reshape(h, w, 3).astype(np.uint8), cent


def main() -> None:
    ap = argparse.ArgumentParser(description="generate the AETHERIUM agent avatar")
    ap.add_argument("--size", type=int, default=1024, help="square edge in pixels")
    ap.add_argument("--k", type=int, default=8, help="K-Means palette clusters")
    ap.add_argument("--out", default=None, help="output path (default: repo root)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out_path = args.out or os.path.join(os.path.dirname(here), "agent_avatar.png")

    t0 = time.time()
    field = mandelbrot(args.size, args.size)
    t1 = time.time()
    art = colourise(field, gradient_lut())
    canvas = compose_sea(art)
    t2 = time.time()
    quantised, cent = kmeans_palette(canvas, k=args.k)
    final = draw_emblem(quantised, cent)
    t3 = time.time()

    Image.fromarray(final).save(out_path, optimize=True)

    print(f"mandelbrot   {args.size}x{args.size}   {t1 - t0:5.2f}s")
    print(f"compose+glow {'':14s} {t2 - t1:5.2f}s")
    print(f"k-means k={args.k:<3d}        {t3 - t2:5.2f}s")
    print("palette:", " ".join("#%02x%02x%02x" % tuple(int(v) for v in c) for c in cent))
    print(f"wrote {out_path}  ({os.path.getsize(out_path) // 1024} KiB)")


if __name__ == "__main__":
    main()
