"""AlphaEarth Foundations multi-year temporal embedding delta extractor (2024->2025, 2021->2025, 2017->2025).

Separates active extraction sites from static bare soil / pale rock / gullies by measuring
how fast the proposal core embedding changes relative to its surrounding ring:
  - `aef_change_contrast_24_25` > 0 -> core changed more than background landscape (seasonal harmattan cancels out)
  - works equally in cloudy South Nigeria because AEF embeddings are annual composites.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ngindex.satellite.earth_embeddings import fetch_foundation_embeddings_for_grid
from ngindex.satellite.sentinel2_cog import bbox_from_center

logger = logging.getLogger(__name__)

AEF_TEMPORAL_FEATURE_NAMES: tuple[str, ...] = (
    "aef_cos_dist_24_25_core",
    "aef_cos_dist_24_25_ring",
    "aef_change_contrast_24_25",
    "aef_l2_delta_24_25_core",
    "aef_cos_dist_21_25_core",
    "aef_change_contrast_21_25",
    "aef_cos_dist_17_25_core",
    "aef_temporal_valid_24_25",
    "aef_temporal_valid_21_25",
    "aef_temporal_valid_17_25",
)


def _pair_delta(
    e_old: np.ndarray,
    e_new: np.ndarray,
    m_core: np.ndarray,
    m_ring: np.ndarray,
    valid: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Compute (cos_core, cos_ring, contrast, l2_core, valid_flag) between two unit-norm (64, H, W) embeddings."""
    mc = m_core & valid
    mr = m_ring & valid
    if int(mc.sum()) < 4 or int(mr.sum()) < 4:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # Per-pixel cosine distance = 1 - dot(e_old, e_new) (clamped to [0, 2])
    dot = np.sum(e_old * e_new, axis=0)
    cos_d = np.clip(1.0 - dot, 0.0, 2.0)
    l2_d = np.linalg.norm(e_new - e_old, axis=0)

    c_core = float(np.median(cos_d[mc]))
    c_ring = float(np.median(cos_d[mr]))
    l2_core = float(np.median(l2_d[mc]))
    return c_core, c_ring, c_core - c_ring, l2_core, 1.0


def compute_aef_temporal_features(
    emb_by_year: dict[int, np.ndarray],
    valid_by_year: dict[int, np.ndarray] | None = None,
    *,
    center_radius_px: int = 8,
    ring_outer_px: int = 24,
) -> dict[str, float]:
    """Compute multi-year AEF embedding delta features (2024->2025, 2021->2025, 2017->2025) core vs ring."""
    out = {k: 0.0 for k in AEF_TEMPORAL_FEATURE_NAMES}
    e25 = emb_by_year.get(2025)
    if e25 is None or e25.ndim != 3:
        return out

    _, h, w = e25.shape
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(yy - (h - 1) / 2.0, xx - (w - 1) / 2.0)
    r_in = float(max(2, center_radius_px))
    r_out = float(max(r_in + 4, ring_outer_px))
    m_core = dist <= r_in
    m_ring = (dist > r_in) & (dist <= r_out)
    v25 = (valid_by_year or {}).get(2025, np.ones((h, w), dtype=bool))

    for yr, prefix in ((2024, "24_25"), (2021, "21_25"), (2017, "17_25")):
        e_old = emb_by_year.get(yr)
        if e_old is None or e_old.shape != e25.shape:
            continue
        v_old = (valid_by_year or {}).get(yr, np.ones((h, w), dtype=bool))
        v_both = v25 & v_old
        c_core, c_ring, contrast, l2_core, vflag = _pair_delta(e_old, e25, m_core, m_ring, v_both)
        out[f"aef_cos_dist_{prefix}_core"] = round(c_core, 5)
        out[f"aef_temporal_valid_{prefix}"] = vflag
        if prefix == "24_25":
            out["aef_cos_dist_24_25_ring"] = round(c_ring, 5)
            out["aef_change_contrast_24_25"] = round(contrast, 5)
            out["aef_l2_delta_24_25_core"] = round(l2_core, 5)
        elif prefix == "21_25":
            out["aef_change_contrast_21_25"] = round(contrast, 5)

    return out


def _cmd_enrich(args: argparse.Namespace) -> int:
    in_path = Path(args.in_npz).expanduser()
    data = dict(np.load(in_path, allow_pickle=True))
    lats = data["lats"]
    lons = data["lons"]
    X_tab = data["X_tab"].astype(np.float32)
    fnames = [str(x) for x in data["feature_names"].tolist()] if "feature_names" in data else []
    years = [int(y) for y in args.years.split(",") if y.strip().isdigit()]
    if 2025 not in years:
        years.append(2025)

    n = len(lats)
    extra = np.zeros((n, len(AEF_TEMPORAL_FEATURE_NAMES)), dtype=np.float32)
    ok_24_25 = 0

    for i in range(n):
        lat_i, lon_i = float(lats[i]), float(lons[i])
        bbox = bbox_from_center(lat_i, lon_i, radius_km=float(args.radius_km))
        utm_zone = int((lon_i + 180.0) / 6.0) + 1
        crs = f"EPSG:{32600 + utm_zone}" if lat_i >= 0 else f"EPSG:{32700 + utm_zone}"

        emb_by_y: dict[int, np.ndarray] = {}
        val_by_y: dict[int, np.ndarray] = {}
        for yr in years:
            try:
                res = fetch_foundation_embeddings_for_grid(
                    bbox,
                    crs,
                    (int(args.grid_size), int(args.grid_size)),
                    preferred_year=yr,
                )
                if res is not None:
                    emb_by_y[yr], val_by_y[yr] = res
            except Exception as exc:
                logger.warning("AEF fetch failed yr=%d idx=%d: %s", yr, i, exc)

        feats = compute_aef_temporal_features(emb_by_y, val_by_y)
        if feats["aef_temporal_valid_24_25"] >= 0.5:
            ok_24_25 += 1
        extra[i] = np.asarray([feats[k] for k in AEF_TEMPORAL_FEATURE_NAMES], dtype=np.float32)
        if (i + 1) % 50 == 0 or i + 1 == n:
            logger.info("AEF temporal enriched %d/%d (valid_24_25=%d)", i + 1, n, ok_24_25)

    data["X_tab"] = np.hstack([X_tab, extra]).astype(np.float32)
    data["feature_names"] = np.asarray(fnames + list(AEF_TEMPORAL_FEATURE_NAMES), dtype=object)

    out_path = Path(args.out_npz).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **data)
    logger.info("Saved AEF-temporal enriched archive %s (X_tab=%s, valid_24_25=%d/%d)", out_path, data["X_tab"].shape, ok_24_25, n)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AlphaEarth multi-year temporal embedding delta enricher.")
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("enrich", help="Append 10 AEF temporal delta features onto X_tab in a patches/emceddings .npz")
    pe.add_argument("--in-npz", required=True)
    pe.add_argument("--out-npz", required=True)
    pe.add_argument("--years", default="2021,2024,2025", help="Comma-separated AEF years to diff against 2025.")
    pe.add_argument("--radius-km", type=float, default=0.9)
    pe.add_argument("--grid-size", type=int, default=48)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    return _cmd_enrich(args)


if __name__ == "__main__":
    raise SystemExit(main())
