"""2D bench-texture feature extractor (Sobel, Gabor anisotropy, GLCM-lite) computed core vs ring on proposal patches.

Pure numpy/scipy (zero scikit-image dependency). Directly targets separating terraced quarry benches
from flat savanna, smooth river sandbars, and unstructured bare soil.
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import convolve, sobel

logger = logging.getLogger(__name__)

TEXTURE_FEATURE_NAMES: tuple[str, ...] = (
    "tex_sobel_core_mean",
    "tex_sobel_core_p90",
    "tex_sobel_ring_mean",
    "tex_sobel_core_ring_diff",
    "tex_sobel_dir_entropy",
    "tex_gabor_core_energy",
    "tex_gabor_ring_energy",
    "tex_gabor_core_ring_diff",
    "tex_gabor_orient_anisotropy",
    "tex_glcm_contrast_core",
    "tex_glcm_homogeneity_core",
    "tex_glcm_entropy_core",
    "tex_glcm_contrast_ring",
    "tex_glcm_contrast_diff",
    "tex_bsi_sobel_core_mean",
    "tex_swir_sobel_core_mean",
)


def _gabor_kernel(theta: float, wavelength: float = 4.5, sigma: float = 2.0, ksize: int = 9) -> np.ndarray:
    half = ksize // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    xr = xx * math.cos(theta) + yy * math.sin(theta)
    yr = -xx * math.sin(theta) + yy * math.cos(theta)
    env = np.exp(-0.5 * (xr * xr + yr * yr) / (sigma * sigma))
    wave = np.cos((2.0 * math.pi * xr) / wavelength)
    kern = env * wave
    kern -= float(kern.mean())
    norm = float(np.linalg.norm(kern)) + 1e-8
    return (kern / norm).astype(np.float32)


_GABOR_BANK: list[np.ndarray] = [
    _gabor_kernel(theta, wavelength=wl, sigma=2.0, ksize=9)
    for wl in (4.0, 7.0)
    for theta in (0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0)
]


def _glcm_lite_stats(img: np.ndarray, mask: np.ndarray, n_levels: int = 8) -> tuple[float, float, float]:
    """Compute quantized GLCM (contrast, homogeneity, entropy) over 4 offsets inside mask."""
    vals = img[mask]
    if vals.size < 16:
        return 0.0, 1.0, 0.0
    lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
    if hi - lo < 1e-6:
        return 0.0, 1.0, 0.0
    q = np.clip(((img - lo) / (hi - lo) * (n_levels - 1)).astype(np.int32), 0, n_levels - 1)

    glcm = np.zeros((n_levels, n_levels), dtype=np.float64)
    offsets = ((0, 1), (1, 0), (1, 1), (1, -1))
    h, w = img.shape
    for dy, dx in offsets:
        y0, y1 = max(0, -dy), min(h, h - dy)
        x0, x1 = max(0, -dx), min(w, w - dx)
        valid = mask[y0:y1, x0:x1] & mask[y0 + dy : y1 + dy, x0 + dx : x1 + dx]
        if not valid.any():
            continue
        a = q[y0:y1, x0:x1][valid]
        b = q[y0 + dy : y1 + dy, x0 + dx : x1 + dx][valid]
        np.add.at(glcm, (a, b), 1.0)
        np.add.at(glcm, (b, a), 1.0)

    total = float(glcm.sum())
    if total <= 0:
        return 0.0, 1.0, 0.0
    p = glcm / total
    ii, jj = np.mgrid[0:n_levels, 0:n_levels]
    diff = ii - jj
    contrast = float(np.sum((diff * diff) * p))
    homogeneity = float(np.sum(p / (1.0 + np.abs(diff))))
    nz = p > 0
    entropy = float(-np.sum(p[nz] * np.log(p[nz] + 1e-12)))
    return contrast, homogeneity, entropy


def compute_patch_texture_features(patches: np.ndarray) -> np.ndarray:
    """Extract 16 core-vs-ring Sobel/Gabor/GLCM-lite features from (N, C>=6, H, W) proposal patches."""
    arr = np.nan_to_num(np.asarray(patches, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n, c, h, w = arr.shape
    out = np.zeros((n, len(TEXTURE_FEATURE_NAMES)), dtype=np.float32)

    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(yy - (h - 1) / 2.0, xx - (w - 1) / 2.0)
    max_r = max(2.0, min(h, w) / 2.0)
    m_core = dist <= 0.30 * max_r
    m_ring = (dist > 0.30 * max_r) & (dist <= 0.72 * max_r)
    if not m_core.any():
        m_core = np.ones((h, w), dtype=bool)
    if not m_ring.any():
        m_ring = np.ones((h, w), dtype=bool)

    for i in range(n):
        gray = (arr[i, 0] + arr[i, 1] + arr[i, 2]) / 3.0 if c >= 3 else arr[i, 0]
        gx = sobel(gray, axis=1)
        gy = sobel(gray, axis=0)
        mag = np.hypot(gx, gy)

        s_core = float(np.mean(mag[m_core]))
        s_p90 = float(np.percentile(mag[m_core], 90))
        s_ring = float(np.mean(mag[m_ring]))

        # Gradient orientation entropy (lower = parallel terraced benches; higher = isotropic noise)
        ang = np.arctan2(gy[m_core], gx[m_core]) % math.pi
        weights = mag[m_core]
        hist, _ = np.histogram(ang, bins=8, range=(0.0, math.pi), weights=weights)
        hsum = float(hist.sum())
        if hsum > 1e-8:
            hp = hist / hsum
            dir_ent = float(-np.sum(hp[hp > 0] * np.log(hp[hp > 0] + 1e-12)))
        else:
            dir_ent = 0.0

        # Gabor filter bank responses (mean energy across 8 kernels + orientation anisotropy)
        core_energies = []
        ring_energies = []
        orient_energies = np.zeros(4, dtype=np.float32)
        for ki, kern in enumerate(_GABOR_BANK):
            resp = np.abs(convolve(gray, kern, mode="nearest"))
            ec = float(np.mean(resp[m_core]))
            er = float(np.mean(resp[m_ring]))
            core_energies.append(ec)
            ring_energies.append(er)
            orient_energies[ki % 4] += ec
        g_core = float(np.mean(core_energies))
        g_ring = float(np.mean(ring_energies))
        g_aniso = float(np.max(orient_energies) / (np.mean(orient_energies) + 1e-6))

        glcm_c, glcm_h, glcm_e = _glcm_lite_stats(gray, m_core)
        glcm_cr, _, _ = _glcm_lite_stats(gray, m_ring)

        swir_s = float(np.mean(np.hypot(sobel(arr[i, 3], axis=1), sobel(arr[i, 3], axis=0))[m_core])) if c >= 4 else 0.0
        bsi_s = float(np.mean(np.hypot(sobel(arr[i, 5], axis=1), sobel(arr[i, 5], axis=0))[m_core])) if c >= 6 else 0.0

        out[i] = np.asarray(
            [
                s_core,
                s_p90,
                s_ring,
                s_core - s_ring,
                dir_ent,
                g_core,
                g_ring,
                g_core - g_ring,
                g_aniso,
                glcm_c,
                glcm_h,
                glcm_e,
                glcm_cr,
                glcm_c - glcm_cr,
                bsi_s,
                swir_s,
            ],
            dtype=np.float32,
        )

    return out


def _cmd_enrich(args: argparse.Namespace) -> int:
    in_path = Path(args.in_npz).expanduser()
    data = dict(np.load(in_path, allow_pickle=True))
    if "patches" not in data:
        raise KeyError(f"Expected 'patches' array in {in_path}")
    patches = data["patches"].astype(np.float32)
    tex = compute_patch_texture_features(patches)
    X_tab = data["X_tab"].astype(np.float32)
    fnames = [str(x) for x in data["feature_names"].tolist()] if "feature_names" in data else []
    data["X_tab"] = np.hstack([X_tab, tex]).astype(np.float32)
    data["feature_names"] = np.asarray(fnames + list(TEXTURE_FEATURE_NAMES), dtype=object)

    out_path = Path(args.out_npz).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **data)
    logger.info("Saved texture-enriched archive %s (X_tab=%s)", out_path, data["X_tab"].shape)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="2D bench-texture (Sobel/Gabor/GLCM-lite) patch enricher.")
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("enrich", help="Append 16 core-vs-ring texture features onto X_tab in a patches .npz")
    pe.add_argument("--in-npz", required=True)
    pe.add_argument("--out-npz", required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    return _cmd_enrich(args)


if __name__ == "__main__":
    raise SystemExit(main())
