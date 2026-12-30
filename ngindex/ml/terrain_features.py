"""Copernicus GLO-30 DEM/DSM terrain relief, HAND approximation, and temporal-light feature extractor.

Targets the exact failure modes observed in Phase 1:
  - riverbank / sandbar / floodplain FPs  -> low `dem_hand_approx_m`, `dem_is_floodplain`
  - flat bare savanna / pale soil FPs     -> low `dem_tri_m`, `dem_slope_deg_p90`, flat `dem_tpi_m`
  - sunken quarry pit / bench texture     -> negative `dem_tpi_m`, elevated `dem_tri_m` & `dem_slope_deg_p90`
  - static pale rock vs active clearing   -> `temp_abs_change_energy`, `temp_new_clearing_frac`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from rasterio.transform import from_bounds

from ngindex.config import CACHE_DIR
from ngindex.satellite.sentinel2_cog import FEATURE_NAMES, bbox_from_center, configure_gdal_proxy_env

logger = logging.getLogger(__name__)

FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}

TERRAIN_FEATURE_NAMES: tuple[str, ...] = (
    "dem_elev_m",
    "dem_slope_deg_med",
    "dem_slope_deg_p90",
    "dem_local_relief_m",
    "dem_tri_m",
    "dem_tpi_m",
    "dem_hand_approx_m",
    "dem_hand_p10_m",
    "dem_is_floodplain",
    "dem_valid",
)

TEMPORAL_LIGHT_FEATURE_NAMES: tuple[str, ...] = (
    "temp_delta_bsi_med",
    "temp_delta_ndvi_med",
    "temp_delta_ndvi_p25",
    "temp_bare_persistence",
    "temp_new_clearing_frac",
    "temp_abs_change_energy",
)

COMBINED_EXTRA_FEATURE_NAMES: tuple[str, ...] = TERRAIN_FEATURE_NAMES + TEMPORAL_LIGHT_FEATURE_NAMES

STAC_PC_SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


def compute_terrain_and_hand_features(
    dem_arr: np.ndarray,
    *,
    pixel_size_m: float = 30.0,
    center_radius_px: int = 6,
    ring_outer_px: int = 18,
    water_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute slope, relief, TRI bench-roughness proxy, TPI pit index, and approximate HAND from a DEM patch."""
    arr = np.asarray(dem_arr, dtype=np.float32)
    valid = np.isfinite(arr) & (arr > -500.0) & (arr < 6000.0)
    if arr.ndim != 2 or int(valid.sum()) < 9:
        return {k: 0.0 for k in TERRAIN_FEATURE_NAMES}

    # Fill isolated invalid pixels with global median for stable finite differences
    med_all = float(np.median(arr[valid]))
    filled = np.where(valid, arr, med_all)

    h, w = filled.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    dist = np.hypot(yy - cy, xx - cx)

    r_in = float(max(2, center_radius_px))
    r_out = float(max(r_in + 3, ring_outer_px))
    m_center = (dist <= r_in) & valid
    m_ring = (dist > r_in) & (dist <= r_out) & valid
    if not m_center.any():
        m_center = valid
    if not m_ring.any():
        m_ring = valid

    # Gradient slope in degrees
    px = max(1.0, float(pixel_size_m))
    dy, dx = np.gradient(filled, px)
    slope_deg = np.degrees(np.arctan(np.hypot(dx, dy)))

    # Terrain Ruggedness Index (mean absolute elevation difference to 4-neighbors)
    padded = np.pad(filled, 1, mode="edge")
    tri = (
        np.abs(padded[1:-1, 1:-1] - padded[:-2, 1:-1])
        + np.abs(padded[1:-1, 1:-1] - padded[2:, 1:-1])
        + np.abs(padded[1:-1, 1:-1] - padded[1:-1, :-2])
        + np.abs(padded[1:-1, 1:-1] - padded[1:-1, 2:])
    ) / 4.0

    elev_center = float(np.median(filled[m_center]))
    elev_ring = float(np.median(filled[m_ring]))
    tpi_m = elev_center - elev_ring

    local_vals = filled[valid & (dist <= r_out * 1.5)]
    if len(local_vals) < 5:
        local_vals = filled[valid]
    local_relief = float(np.percentile(local_vals, 95) - np.percentile(local_vals, 5))

    # HAND approximation: height above local drainage proxy (known water pixels if present, else local 5th pct low)
    if water_mask is not None and water_mask.shape == arr.shape and int((water_mask & valid).sum()) >= 3:
        drain_base = float(np.percentile(filled[water_mask & valid], 50))
    else:
        drain_base = float(np.percentile(filled[valid], 5))
    hand_approx = max(0.0, elev_center - drain_base)
    hand_p10 = max(0.0, float(np.percentile(filled[m_center], 10)) - drain_base)

    is_floodplain = 1.0 if (hand_approx <= 4.0 and float(np.median(slope_deg[m_center])) <= 3.5) else 0.0

    return {
        "dem_elev_m": round(elev_center, 3),
        "dem_slope_deg_med": round(float(np.median(slope_deg[m_center])), 3),
        "dem_slope_deg_p90": round(float(np.percentile(slope_deg[m_center], 90)), 3),
        "dem_local_relief_m": round(local_relief, 3),
        "dem_tri_m": round(float(np.mean(tri[m_center])), 3),
        "dem_tpi_m": round(tpi_m, 3),
        "dem_hand_approx_m": round(hand_approx, 3),
        "dem_hand_p10_m": round(hand_p10, 3),
        "dem_is_floodplain": is_floodplain,
        "dem_valid": 1.0,
    }


def compute_temporal_light_features(
    chip_features: np.ndarray,
    *,
    center_radius_px: int = 8,
    center_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute lightweight 2-date change & persistence features from a SentinelChip feature stack."""
    if chip_features.ndim != 3 or chip_features.shape[0] < len(FEATURE_NAMES):
        return {k: 0.0 for k in TEMPORAL_LIGHT_FEATURE_NAMES}

    _, h, w = chip_features.shape
    if center_mask is not None and center_mask.shape == (h, w) and bool(center_mask.any()):
        m = center_mask.astype(bool)
    else:
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.hypot(yy - (h - 1) / 2.0, xx - (w - 1) / 2.0)
        m = dist <= float(max(2, center_radius_px))

    ndvi_now = np.nan_to_num(chip_features[FEAT_IDX["ndvi_now"]][m], nan=0.0)
    bsi_now = np.nan_to_num(chip_features[FEAT_IDX["bsi_now"]][m], nan=0.0)
    d_ndvi = np.nan_to_num(chip_features[FEAT_IDX["delta_ndvi"]][m], nan=0.0)
    d_bsi = np.nan_to_num(chip_features[FEAT_IDX["delta_bsi"]][m], nan=0.0)

    ndvi_base = ndvi_now - d_ndvi
    bare_now = ndvi_now < 0.19
    bare_base = ndvi_base < 0.19
    bare_persistence = float(np.mean(bare_now & bare_base))
    new_clearing = float(np.mean(bare_now & (d_ndvi < -0.06)))
    change_energy = float(np.median(np.hypot(d_ndvi, d_bsi)))

    return {
        "temp_delta_bsi_med": round(float(np.median(d_bsi)), 5),
        "temp_delta_ndvi_med": round(float(np.median(d_ndvi)), 5),
        "temp_delta_ndvi_p25": round(float(np.percentile(d_ndvi, 25)), 5),
        "temp_bare_persistence": round(bare_persistence, 5),
        "temp_new_clearing_frac": round(new_clearing, 5),
        "temp_abs_change_energy": round(change_energy, 5),
    }


def _dem_cache_path(lat: float, lon: float, radius_km: float, pixel_size_m: float, cache_dir: Path | None = None) -> Path:
    base = cache_dir or (CACHE_DIR / "dem_chips")
    base.mkdir(parents=True, exist_ok=True)
    key = f"glo30|{lat:.4f}|{lon:.4f}|{radius_km:.2f}|{pixel_size_m:.1f}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    return base / f"dem_{digest}.npz"


def fetch_glo30_dem_patch(
    lat: float,
    lon: float,
    *,
    radius_km: float = 1.2,
    pixel_size_m: float = 30.0,
    cache_dir: Path | None = None,
    timeout_s: float = 30.0,
) -> np.ndarray | None:
    """Fetch a Copernicus GLO-30 DEM patch centered on (lat, lon) via public Planetary Computer STAC with disk cache."""
    import httpx
    import rasterio

    cpath = _dem_cache_path(lat, lon, radius_km, pixel_size_m, cache_dir=cache_dir)
    if cpath.exists():
        try:
            with np.load(cpath) as z:
                return z["dem"].astype(np.float32)
        except Exception:
            pass

    configure_gdal_proxy_env()
    bbox = bbox_from_center(lat, lon, radius_km=radius_km)
    payload = {"collections": ["cop-dem-glo-30"], "bbox": list(bbox), "limit": 4}
    try:
        resp = httpx.post(STAC_PC_SEARCH_URL, json=payload, timeout=timeout_s)
        resp.raise_for_status()
        items = resp.json().get("features", [])
        if not items:
            return None
        href = items[0].get("assets", {}).get("data", {}).get("href")
        if not href:
            return None
    except Exception as exc:
        logger.warning("GLO-30 STAC search failed at (%.4f, %.4f): %s", lat, lon, exc)
        return None

    # Reproject window into a local UTM grid centered on (lat, lon)
    utm_zone = int((lon + 180.0) / 6.0) + 1
    dst_crs = f"EPSG:{32600 + utm_zone}" if lat >= 0 else f"EPSG:{32700 + utm_zone}"
    to_utm = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    minx, miny = to_utm.transform(bbox[0], bbox[1])
    maxx, maxy = to_utm.transform(bbox[2], bbox[3])
    width = max(16, int(round((maxx - minx) / pixel_size_m)))
    height = max(16, int(round((maxy - miny) / pixel_size_m)))
    dst_transform = from_bounds(minx, miny, maxx, maxy, width, height)
    dst_arr = np.full((height, width), np.nan, dtype=np.float32)

    try:
        with rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
        ):
            with rasterio.open(href) as src:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=dst_arr,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                    dst_nodata=np.nan,
                )
    except Exception as exc:
        logger.warning("GLO-30 COG read failed at (%.4f, %.4f): %s", lat, lon, exc)
        return None

    np.savez_compressed(cpath, dem=dst_arr.astype(np.float16))
    return dst_arr


def _cmd_enrich(args: argparse.Namespace) -> int:
    from ngindex.satellite.sentinel2_cog import fetch_multitemporal_chip

    in_path = Path(args.in_npz).expanduser()
    data = dict(np.load(in_path, allow_pickle=True))
    lats = data["lats"]
    lons = data["lons"]
    X_tab = data["X_tab"].astype(np.float32)
    fnames = [str(x) for x in data["feature_names"].tolist()] if "feature_names" in data else []

    n = len(lats)
    extra = np.zeros((n, len(COMBINED_EXTRA_FEATURE_NAMES)), dtype=np.float32)
    dem_ok = 0

    for i in range(n):
        lat_i, lon_i = float(lats[i]), float(lons[i])
        dem_feats = {k: 0.0 for k in TERRAIN_FEATURE_NAMES}
        if not args.skip_dem:
            dem = fetch_glo30_dem_patch(lat_i, lon_i, radius_km=float(args.radius_km), pixel_size_m=float(args.dem_pixel_m))
            if dem is not None:
                dem_feats = compute_terrain_and_hand_features(dem, pixel_size_m=float(args.dem_pixel_m))
                if dem_feats["dem_valid"] >= 0.5:
                    dem_ok += 1

        temp_feats = {k: 0.0 for k in TEMPORAL_LIGHT_FEATURE_NAMES}
        if not args.skip_temporal:
            bbox = bbox_from_center(lat_i, lon_i, radius_km=0.9)
            chip = fetch_multitemporal_chip(bbox, pixel_size_m=20.0, max_cloud=25.0)
            if chip is not None:
                temp_feats = compute_temporal_light_features(chip.features)

        row_vals = [dem_feats[k] for k in TERRAIN_FEATURE_NAMES] + [temp_feats[k] for k in TEMPORAL_LIGHT_FEATURE_NAMES]
        extra[i] = np.asarray(row_vals, dtype=np.float32)
        if (i + 1) % 50 == 0 or i + 1 == n:
            logger.info("Enriched %d/%d proposals (dem_ok=%d)", i + 1, n, dem_ok)

    data["X_tab"] = np.hstack([X_tab, extra]).astype(np.float32)
    data["feature_names"] = np.asarray(fnames + list(COMBINED_EXTRA_FEATURE_NAMES), dtype=object)

    out_path = Path(args.out_npz).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **data)
    logger.info("Saved enriched archive %s (X_tab=%s, dem_ok=%d/%d)", out_path, data["X_tab"].shape, dem_ok, n)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GLO-30 DEM/HAND terrain and temporal-light feature extractor.")
    sub = p.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("enrich", help="Append terrain+HAND+temporal-light features onto X_tab in a patches/embeddings .npz")
    pe.add_argument("--in-npz", required=True)
    pe.add_argument("--out-npz", required=True)
    pe.add_argument("--radius-km", type=float, default=1.2)
    pe.add_argument("--dem-pixel-m", type=float, default=30.0)
    pe.add_argument("--skip-dem", action="store_true")
    pe.add_argument("--skip-temporal", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    return _cmd_enrich(args)


if __name__ == "__main__":
    raise SystemExit(main())
