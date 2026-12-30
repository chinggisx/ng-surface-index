"""Windowed Sentinel-2 L2A Cloud-Optimized GeoTIFF (COG) reader & 14-feature spectral/temporal engine."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
from pyproj import Transformer
from scipy.ndimage import uniform_filter


def configure_gdal_proxy_env() -> str | None:
    """Propagate standard HTTPS/HTTP proxy environment variables into GDAL_HTTP_PROXY for rasterio/VSICURL."""
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.tiff")
    os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
    os.environ.setdefault("GDAL_HTTP_MULTIPLEX", "YES")
    os.environ.setdefault("GDAL_HTTP_TIMEOUT", "25")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")
    os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")

    existing = os.environ.get("GDAL_HTTP_PROXY", "").strip()
    if existing:
        return existing

    raw_proxy = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or ""
    ).strip()
    if not raw_proxy:
        return None

    parsed = urlsplit(raw_proxy if "://" in raw_proxy else f"http://{raw_proxy}")
    if parsed.hostname:
        host_port = f"{parsed.hostname}:{parsed.port}" if parsed.port else parsed.hostname
        os.environ["GDAL_HTTP_PROXY"] = host_port
        if parsed.username and not os.environ.get("GDAL_HTTP_PROXYUSERPWD"):
            pwd = parsed.password or ""
            os.environ["GDAL_HTTP_PROXYUSERPWD"] = f"{parsed.username}:{pwd}"
        return host_port

    os.environ["GDAL_HTTP_PROXY"] = raw_proxy
    return raw_proxy


configure_gdal_proxy_env()

import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_bounds
from rasterio.windows import from_bounds as window_from_bounds

from ngindex.config import CACHE_DIR, EARTH_SEARCH_STAC_URL, SENTINEL2_COLLECTION, ensure_dirs

logger = logging.getLogger(__name__)

# Earth Search STAC v1 asset names mapped to Sentinel-2 bands
BAND_ASSETS = ("blue", "green", "red", "nir", "swir16", "swir22", "scl")

# 15 explicit physics + temporal features engineered for bright quarries (limestone/granite/marble)
# AND dark open-cast cuts (coal/iron) plus quarry sump water ponds.
FEATURE_NAMES: tuple[str, ...] = (
    "blue",
    "green",
    "red",
    "nir",
    "swir16",
    "swir22",
    "ndvi_now",
    "delta_ndvi",
    "bsi_now",
    "delta_bsi",
    "carbonate_clay_ratio",
    "ferric_iron_ratio",
    "dark_coal_index",
    "mndwi_now",
    "swir_texture_3x3",
)

# SCL classes to mask out: 0=no data, 1=saturated/defective, 3=cloud shadow,
# 8=cloud med prob, 9=cloud high prob, 10=thin cirrus
INVALID_SCL_CLASSES = (0, 1, 3, 8, 9, 10)


@dataclass
class SentinelChip:
    """Co-registered Sentinel-2 L2A multi-temporal chip over a WGS84 bounding box."""

    bbox_wgs84: tuple[float, float, float, float]
    crs: str
    transform: Any
    height: int
    width: int
    pixel_size_m: float
    current_scene_id: str
    current_date: str
    current_cloud: float
    baseline_scene_id: str | None
    baseline_date: str | None
    features: np.ndarray  # shape (15, H, W) float32
    valid_mask: np.ndarray  # shape (H, W) bool


def bbox_from_center(lat: float, lon: float, radius_km: float) -> tuple[float, float, float, float]:
    """Build an approximate WGS84 bounding box around (lat, lon) with half-width radius_km."""
    dlat = radius_km / 110.574
    cos_lat = max(0.2, float(np.cos(np.radians(lat))))
    dlon = radius_km / (111.320 * cos_lat)
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def search_stac_scenes(
    bbox: tuple[float, float, float, float],
    datetime_range: str,
    max_cloud: float = 20.0,
    limit: int = 8,
    timeout: float = 20.0,
) -> list[dict[str, Any]]:
    """Query Earth Search STAC API for low-cloud Sentinel-2 L2A scenes intersecting bbox."""
    payload = {
        "collections": [SENTINEL2_COLLECTION],
        "bbox": [round(float(x), 6) for x in bbox],
        "datetime": datetime_range,
        "query": {"eo:cloud_cover": {"lt": max_cloud}},
        "limit": limit,
        "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
    }
    resp = httpx.post(EARTH_SEARCH_STAC_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    feats = resp.json().get("features", [])
    # Prefer scenes that actually cover the center of the bbox (avoid edge-clipped tiles)
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    ranked = []
    for f in feats:
        fb = f.get("bbox")
        if fb and len(fb) == 4:
            covers_full = fb[0] <= bbox[0] and fb[2] >= bbox[2] and fb[1] <= bbox[1] and fb[3] >= bbox[3]
            covers_center = fb[0] <= cx <= fb[2] and fb[1] <= cy <= fb[3]
        else:
            covers_full = False
            covers_center = True
        if not covers_center:
            continue
        cc = float(f.get("properties", {}).get("eo:cloud_cover", 100.0))
        ranked.append((0 if covers_full else 1, cc, f))
    ranked.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in ranked]


def _scale_reflectance(arr: np.ndarray, item: dict[str, Any], asset: dict[str, Any]) -> np.ndarray:
    """Apply accurate Sentinel-2 L2A surface reflectance scaling to [0, 1].

    Earth Search v1 COGs with `earthsearch:boa_offset_applied = True` have ALREADY had
    the 1000 DN offset subtracted from the pixels, even though `raster:bands` still lists
    `offset: -0.1`. Checking `boa_offset_applied` first prevents double-subtracting 0.1.
    """
    data = arr.astype(np.float32)
    props = item.get("properties", {})
    boa_applied = props.get("earthsearch:boa_offset_applied")
    dt = str(props.get("datetime", ""))[:10]
    if boa_applied is True or (boa_applied is None and dt and dt < "2022-01-25"):
        return np.clip(data * 0.0001, 0.0, 1.0)

    bands_meta = asset.get("raster:bands") or []
    if bands_meta and isinstance(bands_meta[0], dict):
        scale = bands_meta[0].get("scale")
        offset = bands_meta[0].get("offset")
        if scale is not None and offset is not None:
            return np.clip(data * float(scale) + float(offset), 0.0, 1.0)

    return np.clip((data - 1000.0) * 0.0001, 0.0, 1.0)


def _read_single_band(
    href: str,
    bbox_wgs84: tuple[float, float, float, float],
    target_shape: tuple[int, int],
    target_crs: str | None = None,
    is_categorical: bool = False,
) -> tuple[np.ndarray, str, Any]:
    """Read a windowed slice of a remote Sentinel-2 COG using HTTP byte-range requests."""
    resampling = Resampling.nearest if is_categorical else Resampling.bilinear
    with rasterio.open(href) as src:
        crs = str(src.crs)
        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xs, ys = transformer.transform(
            [bbox_wgs84[0], bbox_wgs84[2], bbox_wgs84[0], bbox_wgs84[2]],
            [bbox_wgs84[1], bbox_wgs84[1], bbox_wgs84[3], bbox_wgs84[3]],
        )
        left, right = min(xs), max(xs)
        bottom, top = min(ys), max(ys)

        win = window_from_bounds(left, bottom, right, top, transform=src.transform)
        arr = src.read(
            1,
            window=win,
            out_shape=target_shape,
            boundless=True,
            fill_value=0,
            resampling=resampling,
        )
        out_transform = from_bounds(left, bottom, right, top, target_shape[1], target_shape[0])
        return arr, crs, out_transform


def _read_scene_bands(
    item: dict[str, Any],
    bbox_wgs84: tuple[float, float, float, float],
    target_shape: tuple[int, int],
) -> tuple[dict[str, np.ndarray], np.ndarray, str, Any]:
    """Concurrently read 6 optical/SWIR bands + SCL cloud mask for one STAC scene."""
    assets = item.get("assets", {})
    raw: dict[str, np.ndarray] = {}
    crs_out = ""
    transform_out = None

    def _task(band_key: str):
        asset = assets.get(band_key)
        if not asset or not asset.get("href"):
            raise KeyError(f"Missing asset '{band_key}' in {item.get('id')}")
        arr, crs, tf = _read_single_band(
            asset["href"],
            bbox_wgs84,
            target_shape,
            is_categorical=(band_key == "scl"),
        )
        return band_key, arr, crs, tf, asset

    with ThreadPoolExecutor(max_workers=7) as ex:
        results = list(ex.map(_task, BAND_ASSETS))

    scl = None
    for band_key, arr, crs, tf, asset in results:
        if band_key == "blue":
            crs_out = crs
            transform_out = tf
        if band_key == "scl":
            scl = arr.astype(np.uint8)
        else:
            raw[band_key] = _scale_reflectance(arr, item, asset)

    valid = np.ones(target_shape, dtype=bool)
    if scl is not None:
        for bad in INVALID_SCL_CLASSES:
            valid &= scl != bad
    # Also exclude pure zero nodata pixels across optical bands
    valid &= (raw["blue"] + raw["green"] + raw["red"] + raw["nir"]) > 0.005
    return raw, valid, crs_out, transform_out


def compute_spectral_temporal_features(
    now_bands: dict[str, np.ndarray],
    base_bands: dict[str, np.ndarray] | None = None,
    base_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Compute the 15-feature Sentinel-2 spectral + temporal physics stack (shape: 15, H, W)."""
    eps = 1e-6
    blue = now_bands["blue"].astype(np.float32)
    green = now_bands["green"].astype(np.float32)
    red = now_bands["red"].astype(np.float32)
    nir = now_bands["nir"].astype(np.float32)
    swir16 = now_bands["swir16"].astype(np.float32)
    swir22 = now_bands["swir22"].astype(np.float32)

    ndvi_now = (nir - red) / (nir + red + eps)
    bsi_now = ((swir16 + red) - (nir + blue)) / ((swir16 + red) + (nir + blue) + eps)
    mndwi_now = (green - swir16) / (green + swir16 + eps)

    if base_bands is not None:
        b_blue = base_bands["blue"].astype(np.float32)
        b_red = base_bands["red"].astype(np.float32)
        b_nir = base_bands["nir"].astype(np.float32)
        b_swir16 = base_bands["swir16"].astype(np.float32)
        ndvi_base = (b_nir - b_red) / (b_nir + b_red + eps)
        bsi_base = ((b_swir16 + b_red) - (b_nir + b_blue)) / ((b_swir16 + b_red) + (b_nir + b_blue) + eps)
        delta_ndvi = ndvi_now - ndvi_base
        delta_bsi = bsi_now - bsi_base
        if base_valid is not None:
            delta_ndvi = np.where(base_valid, delta_ndvi, 0.0)
            delta_bsi = np.where(base_valid, delta_bsi, 0.0)
    else:
        delta_ndvi = np.zeros_like(ndvi_now, dtype=np.float32)
        delta_bsi = np.zeros_like(bsi_now, dtype=np.float32)

    carbonate_clay_ratio = np.clip(swir16 / (swir22 + 1e-4), 0.0, 5.0)
    ferric_iron_ratio = np.clip(red / (blue + 1e-4), 0.0, 8.0)

    # Dark Coal Open-Cut Index: dark visible albedo + low vegetation + non-water
    vis_albedo = (blue + green + red) / 3.0
    dark_coal_index = (
        np.clip((0.20 - vis_albedo) * 5.0, 0.0, 1.0)
        * (ndvi_now < 0.18).astype(np.float32)
        * (mndwi_now < 0.0).astype(np.float32)
    ).astype(np.float32)

    # Local 3x3 SWIR16 standard deviation captures terraced quarry benches vs flat fields
    mean_swir = uniform_filter(swir16, size=3, mode="nearest")
    mean_sq = uniform_filter(swir16 * swir16, size=3, mode="nearest")
    swir_texture = np.sqrt(np.maximum(mean_sq - mean_swir * mean_swir, 0.0)).astype(np.float32)

    stack = np.stack(
        [
            blue,
            green,
            red,
            nir,
            swir16,
            swir22,
            np.clip(ndvi_now, -1.0, 1.0),
            np.clip(delta_ndvi, -2.0, 2.0),
            np.clip(bsi_now, -1.0, 1.0),
            np.clip(delta_bsi, -2.0, 2.0),
            carbonate_clay_ratio,
            ferric_iron_ratio,
            dark_coal_index,
            np.clip(mndwi_now, -1.0, 1.0),
            swir_texture,
        ],
        axis=0,
    ).astype(np.float32)
    return stack


DEFAULT_CURRENT_WINDOW = "2025-11-01T00:00:00Z/2026-12-29T23:59:59Z"
DEFAULT_BASELINE_WINDOW = "2020-11-01T00:00:00Z/2022-04-30T23:59:59Z"


def _s2_chip_cache_path(
    bbox_wgs84: tuple[float, float, float, float],
    pixel_size_m: float,
    current_window: str,
    baseline_window: str,
    cache_dir: Path | None = None,
) -> Path:
    key_payload = json.dumps(
        {
            "v": 1,
            "bbox": [round(float(x), 5) for x in bbox_wgs84],
            "pixel_size_m": round(float(pixel_size_m), 2),
            "current_window": current_window,
            "baseline_window": baseline_window,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]
    root = cache_dir if cache_dir is not None else (CACHE_DIR / "chips")
    return root / f"s2_{digest}.npz"


def _load_cached_s2_chip(path: Path) -> SentinelChip | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item()))
            features = np.array(data["features"], dtype=np.float32)
            valid_mask = np.array(data["valid_mask"], dtype=bool)
        tf = Affine(*meta["transform"])
        return SentinelChip(
            bbox_wgs84=tuple(meta["bbox_wgs84"]),
            crs=str(meta["crs"]),
            transform=tf,
            height=int(meta["height"]),
            width=int(meta["width"]),
            pixel_size_m=float(meta["pixel_size_m"]),
            current_scene_id=str(meta["current_scene_id"]),
            current_date=str(meta["current_date"]),
            current_cloud=float(meta["current_cloud"]),
            baseline_scene_id=meta.get("baseline_scene_id"),
            baseline_date=meta.get("baseline_date"),
            features=features,
            valid_mask=valid_mask,
        )
    except Exception as exc:
        logger.debug("Ignoring corrupt S2 chip cache %s: %s", path.name, exc)
        return None


def _save_cached_s2_chip(path: Path, chip: SentinelChip) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "bbox_wgs84": [float(x) for x in chip.bbox_wgs84],
            "crs": chip.crs,
            "transform": list(chip.transform)[:6],
            "height": int(chip.height),
            "width": int(chip.width),
            "pixel_size_m": float(chip.pixel_size_m),
            "current_scene_id": chip.current_scene_id,
            "current_date": chip.current_date,
            "current_cloud": float(chip.current_cloud),
            "baseline_scene_id": chip.baseline_scene_id,
            "baseline_date": chip.baseline_date,
        }
        tmp = path.with_name(f"{path.stem}_{threading.get_ident()}.tmp.npz")
        np.savez_compressed(
            tmp,
            features=chip.features.astype(np.float32, copy=False),
            valid_mask=chip.valid_mask.astype(bool, copy=False),
            meta_json=np.array(json.dumps(meta)),
        )
        tmp.replace(path)
    except Exception as exc:
        logger.debug("Failed writing S2 chip cache %s: %s", path.name, exc)


def fetch_multitemporal_chip(
    bbox_wgs84: tuple[float, float, float, float],
    pixel_size_m: float = 20.0,
    max_cloud: float = 20.0,
    current_window: str = DEFAULT_CURRENT_WINDOW,
    baseline_window: str = DEFAULT_BASELINE_WINDOW,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> SentinelChip | None:
    """Fetch co-registered 2021-baseline & 2025/2026-current Sentinel-2 L2A chip for bbox (with disk cache)."""
    configure_gdal_proxy_env()
    cache_enabled = use_cache and os.environ.get("NGINDEX_DISABLE_CHIP_CACHE", "0").strip() not in {"1", "true", "yes"}
    cache_path = _s2_chip_cache_path(bbox_wgs84, pixel_size_m, current_window, baseline_window, cache_dir=cache_dir)
    if cache_enabled:
        cached = _load_cached_s2_chip(cache_path)
        if cached is not None:
            return cached

    # Estimate target pixel dimensions from WGS84 bbox
    mid_lat = 0.5 * (bbox_wgs84[1] + bbox_wgs84[3])
    width_m = abs(bbox_wgs84[2] - bbox_wgs84[0]) * 111320.0 * max(0.2, float(np.cos(np.radians(mid_lat))))
    height_m = abs(bbox_wgs84[3] - bbox_wgs84[1]) * 110574.0
    width_px = int(np.clip(round(width_m / pixel_size_m), 64, 512))
    height_px = int(np.clip(round(height_m / pixel_size_m), 64, 512))
    target_shape = (height_px, width_px)

    # Current dry-season epoch (with fallback to 2024 dry season for persistently cloudy southern tiles)
    curr_scenes = search_stac_scenes(bbox_wgs84, current_window, max_cloud=max_cloud)
    if not curr_scenes and current_window == DEFAULT_CURRENT_WINDOW:
        curr_scenes = search_stac_scenes(bbox_wgs84, "2024-11-01T00:00:00Z/2026-12-29T23:59:59Z", max_cloud=30.0)
    if not curr_scenes:
        logger.warning("No low-cloud current Sentinel-2 scene found for %s", bbox_wgs84)
        return None

    chosen_curr = None
    now_bands = None
    now_valid = None
    crs_out = ""
    tf_out = None
    for scene in curr_scenes[:3]:
        try:
            nb, nv, crs, tf = _read_scene_bands(scene, bbox_wgs84, target_shape)
            if float(nv.mean()) >= 0.65:
                chosen_curr, now_bands, now_valid, crs_out, tf_out = scene, nb, nv, crs, tf
                break
            if chosen_curr is None and float(nv.mean()) >= 0.35:
                chosen_curr, now_bands, now_valid, crs_out, tf_out = scene, nb, nv, crs, tf
        except Exception as exc:
            logger.debug("Skipping current scene %s: %s", scene.get("id"), exc)

    if chosen_curr is None or now_bands is None or now_valid is None:
        return None

    # Baseline dry-season epoch (2020-2022)
    base_scenes = search_stac_scenes(bbox_wgs84, baseline_window, max_cloud=25.0)
    chosen_base = None
    base_bands = None
    base_valid = None
    for scene in base_scenes[:2]:
        try:
            bb, bv, _bcrs, _btf = _read_scene_bands(scene, bbox_wgs84, target_shape)
            if float(bv.mean()) >= 0.50:
                chosen_base, base_bands, base_valid = scene, bb, bv
                break
        except Exception as exc:
            logger.debug("Skipping baseline scene %s: %s", scene.get("id"), exc)

    features = compute_spectral_temporal_features(now_bands, base_bands, base_valid)

    chip = SentinelChip(
        bbox_wgs84=bbox_wgs84,
        crs=crs_out,
        transform=tf_out,
        height=height_px,
        width=width_px,
        pixel_size_m=pixel_size_m,
        current_scene_id=str(chosen_curr.get("id", "")),
        current_date=str(chosen_curr.get("properties", {}).get("datetime", ""))[:10],
        current_cloud=round(float(chosen_curr.get("properties", {}).get("eo:cloud_cover", 0.0)), 2),
        baseline_scene_id=str(chosen_base.get("id", "")) if chosen_base else None,
        baseline_date=str(chosen_base.get("properties", {}).get("datetime", ""))[:10] if chosen_base else None,
        features=features,
        valid_mask=now_valid,
    )
    if cache_enabled:
        ensure_dirs()
        _save_cached_s2_chip(cache_path, chip)
    return chip
